"""
validate_voltage.py — tentativa de VALIDAR o proxy carga→tensão (voltage.py) com a
única tensão medida que existe nos dados E-Redes: as campanhas de qualidade EN50160.

RESULTADO (2026-06-18): NEGATIVO LIMPO. A tensão dos ficheiros qualidade_energia_*
é % de CONFORMIDADE EN50160 (fração de tempo dentro de ±10% do nominal), não volts,
e está saturada (≥99.6% em todas as bandas de carga). A não-conformidade que existe
NÃO acompanha a carga do PTD (corr loading↔déficit ≈ +0.02; não-monotónica). E o
proxy prevê desvios de −0.4%..−2.5%, MUITO abaixo do limiar ±10% → invisíveis à
conformidade. Logo estes dados não conseguem validar nem calibrar o proxy.

Para validar o proxy seria preciso tensão MEDIDA em volts ao longo do tempo por PTD
(logs de contador / analisador de qualidade), que a E-Redes não publica.

Correr:  .venv/bin/python evaluation/validate_voltage.py
"""
import polars as pl
from fm.paths import EREDES
import numpy as np

RAW = EREDES
BAND_MID = {"0%-19%": 9.5, "20%-39%": 29.5, "40%-59%": 49.5,
            "60%-79%": 69.5, "80%-99%": 89.5}


def main():
    fc = pl.read_csv(RAW / "qualidade_energia_fenomenoscontinuos-final.csv",
                     separator=";", infer_schema_length=3000, ignore_errors=True)
    ptd = pl.read_csv(RAW / "postos-transformacao-distribuicao.csv",
                      separator=";", infer_schema_length=3000, ignore_errors=True)

    # só PTDs (não subestações) → casam com o ficheiro por-PTD do proxy
    j = (fc.filter(pl.col("Tipo de Instalação") == "PTD")
           .join(ptd, left_on="Código", right_on="Installation Code", how="inner"))

    # V-conformidade = pior das 3 fases (% de tempo dentro de EN50160)
    vmin = j.select(pl.min_horizontal(
        [pl.col(c).cast(pl.Float64, strict=False)
         for c in ["Tensão L1", "Tensão L2", "Tensão L3"]]).alias("v"))["v"].to_numpy()
    band = np.array(j["Usage Level [%]"].to_list())     # banda de carga (string)
    use = np.array([BAND_MID.get(b, np.nan) for b in band])
    ok = ~np.isnan(vmin) & ~np.isnan(use)
    vmin_o, use_o = vmin[ok], use[ok]

    print(f"PTDs campanha × postos: join={j.height}, válidos={ok.sum()}")
    print("\nTaxa de NÃO-conformidade de tensão por banda de carga:")
    for b, mid in BAND_MID.items():
        m = (band == b) & ~np.isnan(vmin)
        if m.sum():
            print(f"  {b:8s} n={m.sum():4d}  não-conf={100*(vmin[m]<100).mean():5.1f}%  "
                  f"V-conf médio={vmin[m].mean():.3f}%")

    deficit = 100 - vmin_o
    corr = np.corrcoef(use_o, deficit)[0, 1] if len(use_o) > 1 else float("nan")
    print(f"\ncorr(banda de carga, déficit de conformidade) = {corr:+.3f}")
    print("VEREDICTO: sem relação carga→não-conformidade; o proxy prevê desvios "
          "sub-limiar EN50160 (±10%) → estes dados não o validam nem calibram.")


if __name__ == "__main__":
    main()
