"""
geo.py — resolução semântica de localidades → códigos postais (CP4).

Permite consultar o foundational model por NOME de lugar ("Lisboa", "Porto",
"Sintra") em vez de só por código postal. Usa a base oficial dos CTT
(data/ctt_postal_codes/pt_postal_codes.csv): CP7 → lat/lon → admin1 (distrito)
→ admin2 (concelho). Agrega ao nível CP4 (= 4 primeiros dígitos), que é o nível
dos nós do domínio cp4_consumption do FM.

Uso:
    from fm.geo import LocationResolver
    geo = LocationResolver()
    loc = geo.resolve("Lisboa")            # procura concelho, depois distrito
    loc = geo.resolve("Lisboa", "distrito")
    loc["cp4s"]                            # ['1000', '1050', ...]
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import polars as pl

from fm.paths import CTT

CTT_CSV = CTT / "pt_postal_codes.csv"


def normalize_name(s: str) -> str:
    """Minúsculas + sem acentos + sem espaços nas pontas — para lookup robusto."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.casefold().strip()


class LocationResolver:
    """Mapeia nome de distrito/concelho → conjunto de CP4 + centróide geográfico."""

    def __init__(self, csv_path: Path = CTT_CSV):
        df = pl.read_csv(csv_path).with_columns(
            pl.col("postal_code").str.slice(0, 4).alias("cp4"))
        # chave = (nível, nome_normalizado); concelho e distrito coexistem (ex. "Lisboa")
        self.locations: dict[tuple[str, str], dict] = {}
        for level, col in (("concelho", "admin2"), ("distrito", "admin1")):
            g = df.group_by(col).agg(
                pl.col("cp4").unique().alias("cp4s"),
                pl.col("latitude").mean().alias("lat"),
                pl.col("longitude").mean().alias("lon"))
            for r in g.iter_rows(named=True):
                self.locations[(level, normalize_name(r[col]))] = {
                    "level": level,
                    "name": r[col],
                    "cp4s": sorted(r["cp4s"]),
                    "lat": round(r["lat"], 5),
                    "lon": round(r["lon"], 5),
                }

    def resolve(self, name: str, level: str | None = None) -> dict | None:
        """Devolve a localidade que corresponde a `name`.

        Sem `level`, procura primeiro como concelho (a cidade), depois distrito.
        """
        key = normalize_name(name)
        for lv in ([level] if level else ["concelho", "distrito"]):
            hit = self.locations.get((lv, key))
            if hit:
                return hit
        return None

    def candidates(self, name: str) -> list[dict]:
        """Todos os níveis que correspondem a `name` (ex. "Lisboa" → concelho e distrito)."""
        key = normalize_name(name)
        return [v for (lv, n), v in self.locations.items() if n == key]

    def list_locations(self, known_cp4s: set[str] | None = None) -> list[dict]:
        """Lista localidades resolúveis com a cobertura de CP4 no FM (se `known_cp4s` dado)."""
        out = []
        for v in self.locations.values():
            n_known = len(set(v["cp4s"]) & known_cp4s) if known_cp4s is not None else None
            if known_cp4s is not None and n_known == 0:
                continue
            out.append({"name": v["name"], "level": v["level"],
                        "cp4_total": len(v["cp4s"]), "cp4_known": n_known})
        out.sort(key=lambda x: (x["level"], x["name"]))
        return out
