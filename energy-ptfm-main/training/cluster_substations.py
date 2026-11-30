"""
Hierarchical clustering das subestações pela FORMA do perfil de carga.

Objetivo: ver se há uma hierarquia COMPORTAMENTAL aproveitável (industrial vs
residencial vs turístico/sazonal) para forecasting hierárquico / routing do MoE.

Feature por subestação = perfil médio hora-da-semana (168 = 7 dias × 24h),
z-scored por subestação → clustering sobre a forma, não a escala. Ward linkage.
Caracteriza cada cluster (dia/noite, semana/fim-de-semana, pico, load factor,
geografia) e guarda atribuições + dendrograma + perfis.

Run: .venv/bin/python training/cluster_substations.py
"""
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import silhouette_score

from fm.paths import MODELS, PROCESSED

OUT = MODELS / "substation_clusters"; OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pl.read_parquet(PROCESSED / "substation_load_hourly.parquet",
                         columns=["datetime_utc", "substation_code", "district", "energy_kwh"])
    df = df.with_columns([pl.col("datetime_utc").dt.weekday().alias("dow"),       # 1..7
                          pl.col("datetime_utc").dt.hour().alias("hour")])
    # perfil médio hora-da-semana por subestação
    prof = (df.group_by(["substation_code", "dow", "hour"])
              .agg(pl.col("energy_kwh").mean().alias("e"))
              .with_columns((( pl.col("dow") - 1) * 24 + pl.col("hour")).alias("how")))  # 0..167
    piv = prof.pivot(values="e", index="substation_code", on="how").sort("substation_code")
    codes = piv["substation_code"].to_list()
    M = piv.drop("substation_code").to_numpy()                 # [N, 168]
    # ordenar colunas how 0..167 (pivot pode baralhar)
    order = np.argsort([int(c) for c in piv.columns[1:]])
    M = M[:, order]
    # preencher buracos com a média da linha; dropar subestações quase vazias
    rowmean = np.nanmean(M, axis=1, keepdims=True)
    M = np.where(np.isnan(M), rowmean, M)
    keep = ~np.isnan(M).any(1) & (np.nanstd(M, 1) > 0)
    M, codes = M[keep], [c for c, k in zip(codes, keep) if k]
    raw = M.copy()                                              # perfil em kWh (p/ interpretar)
    # z-score por subestação → forma
    Z = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
    print(f"subestações com perfil utilizável: {len(codes)}")

    link = linkage(Z, method="ward")
    # escolher k por silhueta
    print("\nk  silhueta")
    best_k, best_s = 4, -1
    for k in range(2, 9):
        lab = fcluster(link, k, criterion="maxclust")
        s = silhouette_score(Z, lab)
        print(f"{k}  {s:.3f}" + ("  <-" if s > best_s else ""))
        if s > best_s: best_k, best_s = k, s
    k = best_k
    labels = fcluster(link, k, criterion="maxclust")
    print(f"\nk escolhido = {k} (silhueta {best_s:.3f})")

    # caracterização por cluster (no perfil RAW em kWh)
    raw_w = raw.reshape(len(codes), 7, 24)
    dist = np.array(df.group_by("substation_code").agg(pl.col("district").first())
                    .sort("substation_code").filter(pl.col("substation_code").is_in(codes))["district"].to_list())
    # garantir alinhamento de district com codes
    dmap = dict(zip(df.group_by("substation_code").agg(pl.col("district").first())["substation_code"].to_list(),
                    df.group_by("substation_code").agg(pl.col("district").first())["district"].to_list()))
    dist = np.array([dmap[c] for c in codes])

    print(f"\n{'cl':>2} {'n':>4} {'kWh_méd':>9} {'fds/sem':>8} {'dia/noite':>9} {'pico_h':>6} {'load_f':>6}  top distritos")
    for c in range(1, k + 1):
        m = labels == c
        prof_c = raw_w[m].mean(0)                       # [7,24]
        wd = prof_c[:5].mean(); we = prof_c[5:].mean()
        day = prof_c[:, 8:20].mean(); night = prof_c[:, 0:6].mean()
        hod = prof_c.mean(0)                             # perfil diário médio
        peak = int(hod.argmax())
        lf = hod.mean() / (hod.max() + 1e-9)            # load factor (1=plano/industrial)
        tops = pl.Series(dist[m]).value_counts(sort=True).head(3)
        topstr = ", ".join(f"{r[0]}({r[1]})" for r in tops.iter_rows())
        print(f"{c:>2} {m.sum():>4} {raw[m].mean():>9.0f} {we/wd:>8.2f} {day/night:>9.2f} {peak:>6} {lf:>6.2f}  {topstr}")

    # guardar
    pl.DataFrame({"substation_code": codes, "cluster": labels.tolist()}).write_parquet(OUT / "clusters.parquet")
    fig, ax = plt.subplots(figsize=(14, 5)); dendrogram(link, no_labels=True, ax=ax)
    ax.set_title(f"Subestações — dendrograma (Ward, forma do perfil) — k={k}"); fig.savefig(OUT / "dendrogram.png", dpi=110, bbox_inches="tight")
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in range(1, k + 1):
        ax.plot(raw_w[labels == c].mean(0).mean(0) / raw_w[labels == c].mean(0).mean(), label=f"cl{c} (n={int((labels==c).sum())})")
    ax.set_xlabel("hora do dia"); ax.set_ylabel("carga normalizada"); ax.legend(); ax.set_title("Perfil diário médio por cluster")
    fig.savefig(OUT / "cluster_profiles.png", dpi=110, bbox_inches="tight")
    print(f"\nguardado → {OUT}/ (clusters.parquet, dendrogram.png, cluster_profiles.png)")


if __name__ == "__main__":
    main()
