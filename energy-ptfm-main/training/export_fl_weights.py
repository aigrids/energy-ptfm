"""
Exporta os pesos do foundational model num pacote pronto para Federated Learning.

Saída (em models/<model>/fl_export/):
  - weights.safetensors  : state_dict completo, CPU, fp32, sem pickle
  - manifest.json        : sha256 dos pesos, contagem de params, config da arquitetura,
                           shapes por tensor — o que um cliente precisa para reconstruir
                           o modelo e validar a integridade do round.

Uso:
    .venv/bin/python training/export_fl_weights.py --model fm_v1
    .venv/bin/python training/export_fl_weights.py --model fm_v1 --round 0 --client server
"""
import argparse, hashlib, json, datetime

import torch
from safetensors.torch import save_file

from fm.paths import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fm_v1", help="nome em models/")
    ap.add_argument("--ckpt", default="st_transformer_finetuned.pt")
    ap.add_argument("--round", type=int, default=0, help="nº do round FL (metadados)")
    ap.add_argument("--client", default="global", help="id do cliente/servidor (metadados)")
    args = ap.parse_args()

    model_dir = MODELS / args.model
    ckpt_path = model_dir / args.ckpt
    out_dir = model_dir / "fl_export"
    out_dir.mkdir(exist_ok=True)

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # garantir state_dict puro: tensores contíguos, fp32, em CPU
    clean = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            raise SystemExit(f"chave não-tensor no checkpoint: {k} ({type(v)})")
        clean[k] = v.detach().to(torch.float32).cpu().contiguous()

    n_params = sum(v.numel() for v in clean.values())

    weights_path = out_dir / "weights.safetensors"
    save_file(clean, str(weights_path), metadata={
        "format": "pt",
        "model": args.model,
        "round": str(args.round),
        "client": args.client,
    })

    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg_path = model_dir / "config.json"
    arch = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    manifest = {
        "model": args.model,
        "source_ckpt": str(ckpt_path),
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "round": args.round,
        "client": args.client,
        "n_tensors": len(clean),
        "n_params": n_params,
        "dtype": "float32",
        "weights_file": weights_path.name,
        "weights_sha256": sha,
        "weights_bytes": weights_path.stat().st_size,
        "arch_config": arch,
        "tensor_shapes": {k: list(v.shape) for k, v in clean.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"✓ {weights_path}  ({weights_path.stat().st_size/1e6:.1f} MB)")
    print(f"✓ {out_dir/'manifest.json'}")
    print(f"  params={n_params:,}  tensors={len(clean)}  sha256={sha[:16]}…")


if __name__ == "__main__":
    main()
