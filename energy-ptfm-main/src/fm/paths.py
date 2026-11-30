"""The only place that knows where the repo, data, and checkpoints are.

All code imports from here instead of deriving paths from `__file__` or the cwd —
moving folders (REORG_PLAN.md) becomes a one-line change in this file.
"""

from pathlib import Path

REPO      = Path(__file__).resolve().parents[2]
DATA      = REPO / "data"                       # gitignored (~9 GB)
PROCESSED = DATA / "processed"
EREDES    = DATA / "eredes"
WEATHER   = DATA / "weather"
PRICE     = DATA / "price"
CTT       = DATA / "ctt_postal_codes"
MODELS    = REPO / "models"                     # bundles the API serves + their pretrain parents
ARCHIVE   = MODELS / "archive"                  # legacy bundles (v1.01-v1.04, fm_v2, per-domain, Chronos)
RESULTS   = REPO / "evaluation" / "results"
