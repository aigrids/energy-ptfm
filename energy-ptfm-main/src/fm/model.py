"""
Spatial-Temporal Transformer — foundational model for the Portuguese electricity grid.
Target: ~50M parameters.

Architecture
------------
Input  : [B, N, T, C]  — batch × CPs × context_len × features
         T = 168 h (1 week), C = series features (consumption + ERA5 + price)
Patching: T → P = T/patch_len patches  (patch_len=24h → 14 patches)
Encoder : 6 × SpatioTemporalBlock
            TemporalBlock  — self-attention across patches, per CP  [B·N, P, D]
            SpatialBlock   — self-attention across CPs, per patch   [B·P, N, D]
Pre-training : MAE — reconstruct masked patches (temporal 50%, spatial 20%)
Fine-tuning  : swap MAEDecoder for task-specific head
"""

import math
import random
import torch
import torch.nn as nn

# ── Default hyperparameters (50M target) ──────────────────────────────────────
D_MODEL   = 512
N_HEADS   = 8
FFN_DIM   = 2048
N_BLOCKS  = 6
PATCH_LEN = 12
DROPOUT   = 0.1


# ── Building blocks ───────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """[B, N, P, patch_len·C] → [B, N, P, d_model]"""

    def __init__(self, n_features: int, patch_len: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(n_features * patch_len, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.proj(x))


class TemporalEmbedding(nn.Module):
    """Learned embeddings for hour-of-day, day-of-week, month → d_model."""

    def __init__(self, d_model: int):
        super().__init__()
        dim = d_model // 4
        self.hour_emb  = nn.Embedding(24, dim)
        self.dow_emb   = nn.Embedding(7,  dim)
        self.month_emb = nn.Embedding(12, dim)
        self.proj      = nn.Linear(3 * dim, d_model)

    def forward(self, hour, dow, month):
        # inputs: [B, P] (value at the first timestep of each patch)
        return self.proj(torch.cat([
            self.hour_emb(hour),
            self.dow_emb(dow),
            self.month_emb(month),
        ], dim=-1))  # [B, P, d_model]


class SpatialEmbedding(nn.Module):
    """lat/lon centroid → d_model via small MLP."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, coords):  # [B, N, 2]
        return self.mlp(coords)  # [B, N, d_model]


class StaticEmbedding(nn.Module):
    """Static CP features (total_cpes, smart_meter_pct, …) → d_model."""

    def __init__(self, n_static: int, d_model: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_static, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, static):  # [B, N, n_static]
        return self.mlp(static)  # [B, N, d_model]


def _dense_ffn(d_model, ffn_dim, dropout):
    return nn.Sequential(
        nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model))


class MoEFFN(nn.Module):
    """
    Mixture-of-Experts FFN (Moirai/Switch-style): E experts (cada um = FFN denso),
    router top-k por TOKEN. Substitui o FFN denso dando capacidade sem interferência
    entre domínios — cada token vai aos seus k experts. Compute ≈ k× FFN (não E×).

    Os experts têm a MESMA forma do FFN denso → permite "upcycling": copiar o FFN
    pré-treinado (shared_v2) para cada expert e arrancar = denso. `self.aux_loss`
    guarda a perda de balanceamento de carga (a somar ao objetivo no treino).
    """
    def __init__(self, d_model: int, ffn_dim: int, dropout: float, n_experts: int, top_k: int = 2):
        super().__init__()
        self.E, self.k = n_experts, min(top_k, n_experts)
        self.experts = nn.ModuleList([_dense_ffn(d_model, ffn_dim, dropout) for _ in range(n_experts)])
        self.router  = nn.Linear(d_model, n_experts, bias=False)
        self.aux_loss = torch.zeros(())

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])                       # [T, D]
        gates = torch.softmax(self.router(flat).float(), dim=-1)   # [T, E]
        topv, topi = torch.topk(gates, self.k, dim=-1)        # [T, k]
        topv = (topv / (topv.sum(-1, keepdim=True) + 1e-9)).to(flat.dtype)
        # aux load-balance (Switch): E · Σ (frac_tokens_e · prob_médio_e)
        onehot = torch.zeros_like(gates).scatter_(1, topi, 1.0)
        self.aux_loss = (gates.mean(0) * onehot.mean(0)).sum() * self.E
        out = torch.zeros_like(flat)
        for e in range(self.E):
            sel = (topi == e)                                 # [T, k]
            tok = sel.any(-1)                                 # [T]
            if not torch.any(tok):
                continue
            w = (topv * sel).sum(-1)[tok].unsqueeze(-1)       # peso do gate p/ esses tokens
            out[tok] += w * self.experts[e](flat[tok])
        return out.reshape(shape)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block (attention + FFN, denso ou MoE)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float,
                 n_experts: int = 0, top_k: int = 2):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff    = (MoEFFN(d_model, ffn_dim, dropout, n_experts, top_k)
                      if n_experts and n_experts > 1 else _dense_ffn(d_model, ffn_dim, dropout))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        n = self.norm1(x)
        x = x + self.drop(self.attn(n, n, n)[0])
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class SpatioTemporalBlock(nn.Module):
    """
    One encoder block:
      1. Temporal self-attention — patches per CP  [B·N, P, D]
      2. Spatial  self-attention — CPs per patch   [B·P, N, D]
    """

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float,
                 n_experts: int = 0, top_k: int = 2):
        super().__init__()
        self.temporal = TransformerBlock(d_model, n_heads, ffn_dim, dropout, n_experts, top_k)
        self.spatial  = TransformerBlock(d_model, n_heads, ffn_dim, dropout, n_experts, top_k)

    def forward(self, x):  # [B, N, P, D]
        B, N, P, D = x.shape
        x = x.reshape(B * N, P, D)
        x = self.temporal(x)
        x = x.reshape(B, N, P, D).permute(0, 2, 1, 3).reshape(B * P, N, D)
        x = self.spatial(x)
        x = x.reshape(B, P, N, D).permute(0, 2, 1, 3).contiguous()
        return x  # [B, N, P, D]


# ── MAE decoder ───────────────────────────────────────────────────────────────

class MAEDecoder(nn.Module):
    """Lightweight 2-layer decoder that reconstructs masked patches."""

    def __init__(self, d_model: int, n_heads: int, n_features: int, patch_len: int):
        super().__init__()
        ffn_dim = d_model  # narrower than encoder
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ffn_dim, dropout=0.0)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_features * patch_len)

    def forward(self, x):  # [B, N, P, D]
        B, N, P, D = x.shape
        x = x.reshape(B * N, P, D)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x).reshape(B, N, P, D)
        return self.head(x)  # [B, N, P, n_features·patch_len]


# ── Task heads ────────────────────────────────────────────────────────────────

class LegacyForecastHead(nn.Module):
    """Flatten head — kept for backwards compatibility with v1.00 checkpoints.

    Output: [B, N, n_targets, pred_len]. With n_targets=1 the final Linear has
    out_features=pred_len, identical to the v1.00 head → old checkpoints load.
    """

    def __init__(self, d_model: int, n_patches: int, pred_len: int, n_targets: int = 1):
        super().__init__()
        self.pred_len  = pred_len
        self.n_targets = n_targets
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(n_patches * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len * n_targets),
        )

    def forward(self, x, x_future=None):
        out = self.head(x)  # [B, N, pred_len·n_targets]
        return out.reshape(*out.shape[:-1], self.n_targets, self.pred_len)


class ForecastHead(nn.Module):
    """
    Attention-pooling forecast head — patch-size independent.
    A learnable query attends over all P encoder patches → [B, N, D] → [B, N, pred_len].
    Works for any n_patches; avoids the large flatten Linear of the old design.
    """

    def __init__(self, d_model: int, n_patches: int, pred_len: int, n_targets: int = 1):
        super().__init__()
        self.pred_len  = pred_len
        self.n_targets = n_targets
        self.query = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.attn  = nn.MultiheadAttention(d_model, num_heads=8, dropout=0.1, batch_first=True)
        self.norm  = nn.LayerNorm(d_model)
        self.head  = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len * n_targets),
        )

    def forward(self, x, x_future=None):  # [B, N, P, D]
        B, N, P, D = x.shape
        q  = self.query.squeeze(0).expand(B * N, 1, D)
        kv = x.reshape(B * N, P, D)
        z, _ = self.attn(q, kv, kv)           # [B·N, 1, D]
        z = self.norm(z.squeeze(1))            # [B·N, D]
        return self.head(z).reshape(B, N, self.n_targets, self.pred_len)


class CrossAttentionBlock(nn.Module):
    """Pre-norm self-attention + cross-attention + FFN block."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, q, kv):  # q: [B, T, D], kv: [B, P, D]
        n = self.norm1(q)
        q = q + self.drop(self.self_attn(n, n, n)[0])
        n = self.norm2(q)
        q = q + self.drop(self.cross_attn(n, kv, kv)[0])
        q = q + self.drop(self.ff(self.norm3(q)))
        return q


class CrossAttentionForecastHead(nn.Module):
    """
    Encoder-decoder head for day-ahead forecasting.

    Each future timestep queries the encoder patch representations via
    cross-attention, conditioned on known ERA5 + price covariates.
    """

    def __init__(
        self,
        d_model:           int,
        n_heads:           int,
        n_future_features: int,   # C - 1  (ERA5 + price channels)
        pred_len:          int,
        n_targets:         int   = 1,
        n_layers:          int   = 2,
        dropout:           float = 0.1,
    ):
        super().__init__()
        self.pred_len    = pred_len
        self.n_targets   = n_targets
        self.future_proj = nn.Linear(n_future_features, d_model)
        self.pos_emb     = nn.Embedding(pred_len, d_model)
        self.layers      = nn.ModuleList([
            CrossAttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out  = nn.Linear(d_model, n_targets)

    def forward(self, enc, x_future):  # enc: [B,N,P,D], x_future: [B,N,pred_len,C_fut]
        B, N, P, D = enc.shape
        BN = B * N

        kv = enc.reshape(BN, P, D)

        q  = self.future_proj(x_future.reshape(BN, self.pred_len, -1))
        q  = q + self.pos_emb(torch.arange(self.pred_len, device=enc.device))

        for layer in self.layers:
            q = layer(q, kv)

        out = self.out(self.norm(q))                       # [BN, pred_len, n_targets]
        return out.reshape(B, N, self.pred_len, self.n_targets).transpose(2, 3)


class FutureResidualHead(nn.Module):
    """
    Head v1.00 (flatten) + correção residual de meteo+preço futuros, hora-a-hora.

    base = LegacyForecastHead(z)                    → [B, N, pred_len]  (forecast autoregressivo)
    corr = MLP(x_future) por hora, zero-init        → [B, N, pred_len]  (sensibilidade à meteo)
    out  = base + corr

    A última camada de `corr` arranca a zeros → o head começa idêntico à v1.00
    (no-op) e só aprende uma pequena correção que não pode overfittar (~350 params).
    """

    def __init__(self, d_model: int, n_patches: int, pred_len: int, n_future_features: int,
                 n_targets: int = 1):
        super().__init__()
        self.pred_len  = pred_len
        self.n_targets = n_targets
        self.base = LegacyForecastHead(d_model, n_patches, pred_len, n_targets)
        self.corr = nn.Sequential(
            nn.Linear(n_future_features, 32),
            nn.GELU(),
            nn.Linear(32, n_targets),
        )
        nn.init.zeros_(self.corr[-1].weight)
        nn.init.zeros_(self.corr[-1].bias)

    def forward(self, x, x_future):  # x:[B,N,P,D], x_future:[B,N,pred_len,C_fut]
        base = self.base(x)                                   # [B, N, n_targets, pred_len]
        corr = self.corr(x_future).transpose(2, 3)            # [B, N, n_targets, pred_len]
        return base + corr


# ── Masking utilities ─────────────────────────────────────────────────────────

def make_temporal_mask(
    batch_size: int,
    n_patches: int,
    mask_ratio: float,
    device,
    block_prob: float = 0.3,
) -> torch.BoolTensor:
    """
    Mixed masking per sample:
      - with prob block_prob  → one contiguous block (≥2 patches) + random fill
      - otherwise             → fully random
    Returns [B, P] bool tensor (True = masked).
    """
    n_mask = max(1, round(n_patches * mask_ratio))
    mask   = torch.zeros(batch_size, n_patches, dtype=torch.bool, device=device)

    for b in range(batch_size):
        if random.random() < block_prob and n_mask >= 2:
            blk_len   = random.randint(2, min(n_mask, n_patches - 1))
            blk_start = random.randint(0, n_patches - blk_len)
            chosen    = set(range(blk_start, blk_start + blk_len))
            remaining = n_mask - blk_len
            pool      = [i for i in range(n_patches) if i not in chosen]
            chosen   |= set(random.sample(pool, min(remaining, len(pool))))
        else:
            chosen = set(random.sample(range(n_patches), n_mask))
        for idx in chosen:
            mask[b, idx] = True

    return mask


def make_spatial_mask(
    batch_size: int,
    n_cps: int,
    mask_ratio: float,
    device,
) -> torch.BoolTensor:
    """Random CP masking. Returns [B, N] bool tensor (True = masked)."""
    n_mask = max(1, round(n_cps * mask_ratio))
    mask   = torch.zeros(batch_size, n_cps, dtype=torch.bool, device=device)
    for b in range(batch_size):
        idx = random.sample(range(n_cps), n_mask)
        for i in idx:
            mask[b, i] = True
    return mask


# ── Main model ────────────────────────────────────────────────────────────────

class SpatioTemporalTransformer(nn.Module):
    """
    Foundational Spatial-Temporal Transformer (~50 M parameters).

    Pre-training  : call forward_pretrain()
    Fine-tuning   : attach a head and call forward_finetune()
    """

    def __init__(
        self,
        n_series_features: int,
        n_static_features: int,
        context_len: int   = 168,
        pred_len:    int   = 24,
        n_targets:   int   = 1,    # número de canais-alvo a prever (1 = consumo, v1.00)
        patch_len:   int   = PATCH_LEN,
        d_model:     int   = D_MODEL,
        n_heads:     int   = N_HEADS,
        ffn_dim:     int   = FFN_DIM,
        n_blocks:    int   = N_BLOCKS,
        dropout:     float = DROPOUT,
        mask_ratio_t: float = 0.50,
        mask_ratio_s: float = 0.20,
        legacy_head: bool  = False,   # True → usa FlattenHead (compatibilidade v1.00)
        head_type:   str   = None,    # "legacy" | "attn" | "cross"; None → infere de legacy_head
        n_experts:   int   = 0,       # >1 → encoder com FFN Mixture-of-Experts (capacidade s/ interferência)
        top_k:       int   = 2,       # experts ativos por token
    ):
        super().__init__()
        assert context_len % patch_len == 0, "context_len must be divisible by patch_len"

        self.patch_len      = patch_len
        self.n_patches      = context_len // patch_len
        self.n_series_feat  = n_series_features
        self.n_targets      = n_targets
        self.mask_ratio_t   = mask_ratio_t
        self.mask_ratio_s   = mask_ratio_s

        # Embeddings
        self.patch_emb   = PatchEmbedding(n_series_features, patch_len, d_model)
        self.temporal_emb = TemporalEmbedding(d_model)
        self.spatial_emb  = SpatialEmbedding(d_model)
        self.static_emb   = StaticEmbedding(n_static_features, d_model)
        self.mask_token   = nn.Parameter(torch.zeros(1, 1, 1, d_model))

        # Encoder (FFN denso ou MoE conforme n_experts)
        self.n_experts = n_experts
        self.encoder = nn.ModuleList([
            SpatioTemporalBlock(d_model, n_heads, ffn_dim, dropout, n_experts, top_k)
            for _ in range(n_blocks)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        # Pre-training head
        self.mae_decoder = MAEDecoder(d_model, n_heads, n_series_features, patch_len)

        # Forecasting head (fine-tuning)
        if head_type is None:
            head_type = "legacy" if legacy_head else "attn"
        self.head_type = head_type
        if head_type == "legacy":
            self.forecast_head = LegacyForecastHead(d_model, self.n_patches, pred_len, n_targets)
        elif head_type == "cross":
            # Condiciona cada hora futura na sua meteo+preço conhecidos (cross-attention)
            self.forecast_head = CrossAttentionForecastHead(
                d_model, n_heads, n_series_features - 1, pred_len, n_targets
            )
        elif head_type == "residual":
            # Head v1.00 + correção residual leve (zero-init) da meteo+preço futuros
            self.forecast_head = FutureResidualHead(
                d_model, self.n_patches, pred_len, n_series_features - 1, n_targets
            )
        else:
            self.forecast_head = ForecastHead(d_model, self.n_patches, pred_len, n_targets)

        # Future covariate conditioning: mean-pool ERA5+price over pred_len → d_model
        self.future_proj = nn.Sequential(
            nn.Linear(n_series_features - 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

        self._init_weights()

        # Re-zerar a saída do ramo residual de meteo (o _init_weights acima
        # re-randomiza com xavier) → head arranca como no-op = v1.00.
        if isinstance(self.forecast_head, FutureResidualHead):
            nn.init.zeros_(self.forecast_head.corr[-1].weight)
            nn.init.zeros_(self.forecast_head.corr[-1].bias)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, T, C] → [B, N, P, patch_len·C]"""
        B, N, T, C = x.shape
        return x.reshape(B, N, T // self.patch_len, self.patch_len * C)

    def _embed(self, x_pat, hour, dow, month, coords, static):
        """Build token embeddings from patches + calendar + spatial + static."""
        z  = self.patch_emb(x_pat)                                   # [B, N, P, D]
        z  = z + self.temporal_emb(hour, dow, month).unsqueeze(1)    # broadcast over N
        sp = self.spatial_emb(coords) + self.static_emb(static)      # [B, N, D]
        z  = z + sp.unsqueeze(2)                                      # broadcast over P
        return z

    def _apply_masks(self, z, t_mask, s_mask):
        """Replace masked positions with mask_token.
        t_mask: [B, P], s_mask: [B, N]  (True = masked)
        """
        B, N, P, D = z.shape
        tok = self.mask_token.expand(B, N, P, D)
        # temporal
        t = t_mask[:, None, :, None].expand_as(z)
        z = torch.where(t, tok, z)
        # spatial
        s = s_mask[:, :, None, None].expand_as(z)
        z = torch.where(s, tok, z)
        return z

    def _encode(self, z):
        for blk in self.encoder:
            z = blk(z)
        return self.enc_norm(z)

    def moe_aux_loss(self):
        """Média das perdas de balanceamento de carga dos MoEFFN (0 se denso)."""
        if not self.n_experts:
            return torch.zeros((), device=next(self.parameters()).device)
        losses = [m.aux_loss for m in self.modules() if isinstance(m, MoEFFN)]
        return sum(losses) / max(1, len(losses))

    def upcycle_dense_(self, dense_sd: dict):
        """
        Carrega pesos de um checkpoint DENSO (ex. shared_v2) neste modelo MoE:
        replica o FFN denso (ff.0/ff.3) para CADA expert; o router fica como init;
        o resto (attn/norms/embeddings) copia direto. Devolve as chaves de encoder
        que não vieram do denso (deve ser vazio).
        """
        import re
        tgt = self.state_dict(); new = {}
        for k, v in tgt.items():
            if ".ff.experts." in k:                       # expert j ← ff denso j
                dk = re.sub(r"\.ff\.experts\.\d+\.", ".ff.", k)
                new[k] = dense_sd[dk].clone() if dk in dense_sd else v
            elif ".ff.router." in k:                      # router: manter init
                new[k] = v
            else:
                new[k] = dense_sd[k] if k in dense_sd else v
        self.load_state_dict(new, strict=True)
        skip = ("forecast_head", "future_proj", ".ff.router.", ".ff.experts.")
        return [k for k in tgt if k not in dense_sd and not any(s in k for s in skip)
                and not k.startswith("forecast_head")]

    # ── Forward passes ────────────────────────────────────────────────────────

    def forward_pretrain(self, x, hour, dow, month, coords, static):
        """
        MAE pre-training forward pass.

        Parameters
        ----------
        x      : [B, N, T, C]   — normalised series + covariates
        hour   : [B, P] int      — hour at patch start
        dow    : [B, P] int      — day-of-week at patch start
        month  : [B, P] int      — month at patch start (0-indexed)
        coords : [B, N, 2] float — lat/lon
        static : [B, N, S] float — static CP features

        Returns
        -------
        loss  : scalar
        recon : [B, N, P, patch_len·C]
        mask  : [B, N, P] bool — True on masked positions
        """
        B, N, T, C = x.shape
        x_pat = self.patchify(x)  # [B, N, P, patch_len·C]

        t_mask = make_temporal_mask(B, self.n_patches, self.mask_ratio_t, x.device)
        s_mask = make_spatial_mask(B, N, self.mask_ratio_s, x.device)

        z = self._embed(x_pat, hour, dow, month, coords, static)
        z = self._apply_masks(z, t_mask, s_mask)
        z = self._encode(z)

        recon = self.mae_decoder(z)  # [B, N, P, patch_len·C]

        # Loss on masked positions only, all channels, consumption weighted 5×
        full_mask = (
            t_mask[:, None, :].expand(B, N, self.n_patches) |
            s_mask[:, :, None].expand(B, N, self.n_patches)
        )  # [B, N, P]

        weights = torch.ones(self.n_series_feat * self.patch_len, device=x.device)
        weights[:self.patch_len] = 5.0  # consumption is the first feature channel

        diff  = (recon - x_pat) ** 2                          # [B, N, P, patch_len·C]
        diff  = (diff * weights).mean(-1)                     # [B, N, P]
        loss  = (diff * full_mask).sum() / (full_mask.sum() + 1e-8)

        return loss, recon, full_mask

    def forward_finetune(self, x, hour, dow, month, coords, static, x_future=None):
        """
        Supervised fine-tuning (no masking).
        x_future: [B, N, pred_len, C-1] — known future ERA5 + price covariates.
        Returns [B, N, pred_len] (n_targets=1, retrocompatível) ou
        [B, N, n_targets, pred_len] (multi-alvo).
        """
        x_pat = self.patchify(x)
        z = self._embed(x_pat, hour, dow, month, coords, static)
        z = self._encode(z)                                    # [B, N, P, D]
        if self.head_type in ("cross", "residual"):
            # Head condiciona cada hora futura na sua meteo+preço (sem média!)
            out = self.forecast_head(z, x_future)              # [B, N, n_targets, pred_len]
        else:
            if x_future is not None:
                fut_emb = self.future_proj(x_future.mean(dim=2))  # [B, N, D]
                z = z + fut_emb.unsqueeze(2)                      # broadcast over patches
            out = self.forecast_head(z)                        # [B, N, n_targets, pred_len]
        # Retrocompatibilidade: single-alvo devolve [B, N, pred_len] (forma v1.00).
        return out.squeeze(2) if self.n_targets == 1 else out

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_parameters(self) -> dict:
        groups = {
            "embeddings":    ["patch_emb", "temporal_emb", "spatial_emb", "static_emb", "mask_token"],
            "encoder":       ["encoder"],
            "mae_decoder":   ["mae_decoder"],
            "forecast_head": ["forecast_head", "future_proj"],
        }
        counts = {}
        for name, prefixes in groups.items():
            total = 0
            for prefix in prefixes:
                mod = getattr(self, prefix, None)
                if mod is None:
                    continue
                if isinstance(mod, nn.Parameter):
                    total += mod.numel()
                else:
                    total += sum(p.numel() for p in mod.parameters())
            counts[name] = total
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
