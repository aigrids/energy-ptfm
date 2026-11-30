"""Snapshot das respostas da API para validar o refactor de layout (REORG_PLAN.md).

    python tests/baseline/api_baseline.py capture   # grava tests/baseline/responses/*.json
    python tests/baseline/api_baseline.py check     # compara a API atual com o snapshot

Data fixa e histórica (dados observados em todos os domínios) → respostas determinísticas.
"""
import json
import sys
import urllib.request
from pathlib import Path

BASE_URL = "http://localhost:8000"
DATE = "2025-06-10T00:00:00"
OUT = Path(__file__).parent / "responses"


def get(path: str):
    with urllib.request.urlopen(BASE_URL + path, timeout=600) as r:
        return json.load(r)


def snapshot() -> dict[str, object]:
    snap = {"health": get("/health"), "domains": get("/domains")}
    for d in snap["domains"]:
        snap[f"forecast_{d}"] = get(f"/forecast/domain/{d}/{DATE}")
    return snap


def main(mode: str) -> int:
    snap = snapshot()
    if mode == "capture":
        OUT.mkdir(parents=True, exist_ok=True)
        for name, body in snap.items():
            (OUT / f"{name}.json").write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
        print(f"{len(snap)} respostas gravadas em {OUT}")
        return 0
    expected = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    bad = sorted(n for n in expected.keys() | snap.keys() if expected.get(n) != snap.get(n))
    for n in bad:
        print(f"DIFF {n}")
    print(f"{len(expected) - len(bad)}/{len(expected)} iguais" if not bad else f"{len(bad)} diferenças")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("capture", "check"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
