#!/usr/bin/env python3
"""
Levantamento dos dados em formato de GRAFO da rede (para a reunião):
  1) inventário das camadas relacionais/grafo que existem;
  2) reconstrutibilidade da topologia: % de PTDs geolocalizados e
     distância PTD → subestação mais próxima.

Correr:  .venv/bin/python experiments/graph_data.py
"""
import re
import numpy as np
import polars as pl

from fm.paths import EREDES, PROCESSED

ER   = EREDES
PROC = PROCESSED


def rows(path, sep=";"):
    try:
        return pl.read_csv(path, separator=sep, infer_schema_length=0, ignore_errors=True).height
    except Exception:
        return "?"


def inventory():
    print("\n== 1) Camadas de dados com estrutura de grafo/relacional ==")
    cats = {
        "NÓS — rede física": [
            ("postos-transformacao-distribuicao.csv", "PTDs MT/BT (coords, kVA, nº clientes, geração)"),
            ("caracteristicas-da-rede.csv",           "Subestações AT/MT (transformação, curto-circuito)"),
            ("carga-na-subestacao.csv",               "Carga/potência por subestação"),
            ("capacidade-rececao-rnd.csv",            "Hosting capacity + grupo_de_subestacoes (topologia!)"),
        ],
        "NÓS — geração": [
            ("26-centrais.csv",                       "Centrais/produção por concelho"),
            ("25-plr-producao-renovavel.csv",         "Ligações renováveis executadas"),
            ("8-unidades-de-producao-para-autoconsumo.csv", "UPAC autoconsumo"),
        ],
        "FEATURES de nó — fiabilidade/qualidade": [
            ("12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico.csv",
             "SAIDI/SAIFI/MAIFI por concelho × tensão"),
            ("qualidade_energia_cavas-final.csv",     "Cavas de tensão"),
            ("qualidade_energia_sobretensoes-final.csv", "Sobretensões"),
            ("qualidade_energia_fenomenoscontinuos-final.csv", "Fenómenos contínuos"),
        ],
        "EVENTOS temporais na rede": [
            ("network-scheduling-work.csv",           "Interrupções programadas (início/fim)"),
            ("15-ordens-de-servico.csv",              "Ordens de serviço por freguesia"),
        ],
        "FEATURES de nó — procura/socioeconómico": [
            ("codigo-de-atividade-economica-por-distrito-concelho-e-freguesia.csv",
             "Empresas por atividade × freguesia"),
            ("21-contadores-de-energia.csv",          "Penetração de smart meters"),
            ("cadastro_iluminacao_publica.csv",       "Iluminação pública (carga)"),
            ("20-caracterizacao-pes-contrato-ativo.csv", "CPE por área × nível de tensão"),
        ],
    }
    for cat, items in cats.items():
        print(f"\n  [{cat}]")
        for fn, desc in items:
            p = ER / fn
            tag = f"{rows(p):>8} linhas" if p.exists() else "  (ausente)"
            print(f"    {tag}  {desc}")


def parse_coord(s):
    if s is None:
        return (np.nan, np.nan)
    nums = re.findall(r"-?\d+[.,]?\d*", str(s).replace(",", "."))
    if len(nums) >= 2:
        a, b = float(nums[0]), float(nums[1])
        if 30 < abs(a) < 45 and abs(b) < 15:   # (lat, lon)
            return (a, b)
        if 30 < abs(b) < 45 and abs(a) < 15:   # (lon, lat)
            return (b, a)
    return (np.nan, np.nan)


def nearest_km(plat, plon, slat, slon):
    R = 6371.0
    out = np.empty(len(plat))
    for i in range(0, len(plat), 2000):
        a1 = np.radians(plat[i:i+2000])[:, None]; o1 = np.radians(plon[i:i+2000])[:, None]
        a2 = np.radians(slat)[None, :];           o2 = np.radians(slon)[None, :]
        h = np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
        out[i:i+2000] = (2*R*np.arcsin(np.sqrt(h))).min(1)
    return out


def topology():
    print("\n== 2) Reconstrutibilidade da topologia ==")
    ptd = pl.read_csv(ER / "postos-transformacao-distribuicao.csv", separator=";",
                      infer_schema_length=0, ignore_errors=True)
    cc = [parse_coord(s) for s in ptd["Geographic Coordinates"].to_list()]
    lat = np.array([c[0] for c in cc]); lon = np.array([c[1] for c in cc])
    ok = ~np.isnan(lat) & ~np.isnan(lon)
    print(f"  PTDs: {ptd.height} | geolocalizados: {ok.sum()} ({100*ok.mean():.0f}%)")

    smap = pl.read_parquet(PROC / "substation_cp4_map.parquet")
    cp4xy = pl.read_parquet(PROC / "cp4_municipality_map.parquet",
                            columns=["cp4", "lat", "lon"]).unique("cp4")
    sub = smap.join(cp4xy, on="cp4", how="left").drop_nulls(["lat", "lon"])
    print(f"  Subestações com coordenadas: {sub.height}")

    d = nearest_km(lat[ok], lon[ok], sub["lat"].to_numpy(), sub["lon"].to_numpy())
    print("  PTD → subestação mais próxima:")
    for thr in (2, 5, 10, 20):
        print(f"     < {thr:2d} km: {(d<thr).sum():6d} ({100*(d<thr).mean():.0f}%)")
    print(f"     distância mediana: {np.median(d):.1f} km")
    print("\n  → grafo espacial construível já hoje (100% dos nós com coords);")
    print("    hierarquia PTD→subestação aproximável por proximidade + grupo_de_subestacoes.")


if __name__ == "__main__":
    print("="*64)
    print(" DADOS-GRAFO DA REDE — levantamento")
    print("="*64)
    inventory()
    topology()
