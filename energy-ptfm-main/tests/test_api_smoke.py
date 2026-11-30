"""
Testa a API de forecasts em vários domínios. Arranca a API primeiro:
    .venv/bin/python -m uvicorn fm.api:app --host 0.0.0.0 --port 8000
Depois:
    .venv/bin/python tests/test_api_smoke.py
    .venv/bin/python tests/test_api_smoke.py --base http://localhost:8000 --domain national_pv
"""
import argparse, json, sys, urllib.request, urllib.parse

# data de origem por domínio (dentro da cobertura de cada um, com folga de 24h)
DEFAULT_START = {
    "cp4_consumption": "2024-02-20T00:00:00Z",
    "substation_load": "2026-03-01T00:00:00Z",
    "ev_consumption":  "2025-12-15T00:00:00Z",
    "national_pv":     "2026-01-10T00:00:00Z",
    "national_wind":   "2026-01-10T00:00:00Z",
    "national_hydro":  "2026-01-10T00:00:00Z",
}


def get(base, path, params=None):
    url = base + path + (("?" + urllib.parse.urlencode(params, doseq=True)) if params else "")
    with urllib.request.urlopen(url, timeout=300) as r:
        return json.load(r)


def summarise(res):
    p = res["predictions"]
    vals = [d["value"] for d in p]
    nodes = sorted({d["node"] for d in p})
    print(f"    {res['n_nodes']} nó(s), {res['n_hours']}h, unit={res['unit']} "
          f"| valor min={min(vals):.1f} max={max(vals):.1f}")
    print(f"    1ª hora: {p[0]['datetime_utc']} nó {p[0]['node']} = {p[0]['value']}")
    if len(nodes) > 1:
        print(f"    nós (até 5): {nodes[:5]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--domain", default=None, help="testar só este domínio")
    ap.add_argument("--start", default=None, help="forecast_start ISO (override)")
    a = ap.parse_args()

    print("== /health =="); print(json.dumps(get(a.base, "/health"), indent=2)[:600])
    doms = get(a.base, "/domains")
    print("\n== /domains ==", list(doms))

    targets = [a.domain] if a.domain else list(doms)
    for dom in targets:
        if dom not in doms:
            print(f"\n[{dom}] não servível pela API — ignorado"); continue
        start = a.start or DEFAULT_START.get(dom, "2026-01-10T00:00:00Z")
        print(f"\n[{dom}]  start={start}")
        # 1) todos os nós
        try:
            summarise(get(a.base, f"/forecast/domain/{dom}/{start}"))
        except Exception as e:
            print(f"    ERRO (todos os nós): {e}")
        # 2) um nó específico (demonstra o filtro ?node=)
        nodes = doms[dom]["nodes"]
        if nodes:
            n0 = str(nodes[0])
            try:
                print(f"  filtro node={n0}:")
                summarise(get(a.base, f"/forecast/domain/{dom}/{start}", {"node": n0}))
            except Exception as e:
                print(f"    ERRO (node={n0}): {e}")


if __name__ == "__main__":
    main()
