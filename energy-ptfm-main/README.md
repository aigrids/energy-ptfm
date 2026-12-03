# Energy PTFM — Foundational Model for the Portuguese electricity grid

A spatio-temporal Transformer (PyTorch) that forecasts day-ahead series across the
Portuguese distribution grid from **one shared encoder**: consumption per postal code
(CP4), substation load, EV charging, national production/consumption, and the OMIE
wholesale price. Built at CPES / INESC TEC with E-Redes open data.

The model treats values as continuous (linear patch projection, no tokenizer), uses
factorized time × space attention, RevIN normalization, MAE pre-training and a
supervised fine-tune. Architecture, training, checkpoints, datasets, forecast domains and the
full API reference: [`docs/energy_ptfm.md`](docs/energy_ptfm.md).

## Repository layout

```
src/fm/            importable package (pip install -e .)
  paths.py           the only place that knows where data/ and models/ live
  model.py dataset.py domains.py context_window.py
  predictor.py predictor_fm.py predictor_domain.py
  geo.py grid.py ptd.py voltage.py weather_forecast.py
  api.py             FastAPI app (uvicorn fm.api:app)
training/          pre-training, fine-tuning, calibration, FL export (+ run_*.sh)
evaluation/        benchmarks vs Chronos / OpenSTEF / E-Redes; results/ holds outputs
experiments/       one-off analyses and the 2026-06-24 what-if scenarios
demo/              menu.sh, demo.sh, forecast_day.sh, demo_15m.py, inputs/
tests/             test_api_smoke.py; baseline/ = API snapshot used during refactors
notebooks/         preprocessing, ERA5 access, Chronos fine-tune, legacy pretrain/finetune
docs/              technical documentation (energy_ptfm.md)
logs/              training/eval logs (not included; create it before training)
models/            checkpoints (not included); archive/ = bundles the API no longer serves
data_pipeline/     fetch + rebuild data/ from the public sources (not included; gitignored)
data/              datasets (not included; gitignored, ~9 GB) — see "Data" below
```

All commands below are run from the repository root.

> **Not included in this copy:** the checkpoints in `models/`, the datasets in `data/`,
> the `data_pipeline/` scripts and the historical `logs/`. The API, training and evaluation
> need `models/` and `data/` in place; see "Data" below for the expected layout.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch                 # CPU or CUDA build, as appropriate
.venv/bin/pip install -r requirements.txt   # API runtime deps
.venv/bin/pip install -e .                  # makes `import fm` work from anywhere
mkdir -p logs                               # the training commands below write here
```

Training and evaluation additionally need `matplotlib scikit-learn safetensors`, and the
benchmarks need `chronos-forecasting transformers xgboost holidays`.

## Running the API

Docker (always-on, restarts on reboot; the repo is bind-mounted, so code, data and
checkpoints are read live from this folder):

```bash
docker compose up -d --build     # build + start on :8000 (startup loads models, ~3 min)
docker compose logs -f fm-api
```

Or locally: `.venv/bin/uvicorn fm.api:app --host 0.0.0.0 --port 8000`.
Interactive docs at `http://localhost:8000/docs`. Main endpoints:

| Endpoint | What it returns |
|---|---|
| `GET /health`, `GET /domains` | served domains, their source checkpoint, nodes |
| `GET /locations` | concelhos and distritos you can query by name |
| `GET /forecast/domain/{domain}/{start}?node=…` | day-ahead forecast for any domain |
| `GET /forecast/all?forecast_start=…` | every domain in one call |
| `GET /forecast/location/{name}/{start}` | forecast aggregated by place name (concelho/distrito) |
| `POST /forecast/series` | forecast from a series you send (stateless, Chronos-style) |
| `GET /grid/headroom`, `/grid/expansion`, `/grid/maintenance/{node}` | substation stress, saturation year, maintenance windows |
| `GET /grid/ptd`, `/grid/ptd/validate` | indicative MV/LV transformer-level (PTD) view |
| `GET /forecast/{start}?cp4=…`, `POST /forecast` | legacy CP4 consumption routes (v1.00) |

Parameters and request examples for every route: [`docs/energy_ptfm.md`](docs/energy_ptfm.md#endpoint-reference).

Served checkpoints: `v1.00` (CP4 consumption), `fm_v1` (substations, EV, PV/wind/hydro),
`fm_moe` (extra national series), `fm_15m` (15-minute domains), `price` (OMIE).
`shared_v2` / `shared_v2_15m` are the pre-trained encoders these were fine-tuned from.

## Training

```bash
nohup .venv/bin/python training/pretrain_multidomain.py > logs/pretrain_shared.log 2>&1 &   # MAE pre-train → models/shared_v2
.venv/bin/python training/finetune_multidomain.py 2>&1 | tee logs/finetune_fm.log           # fine-tune → models/fm_moe
.venv/bin/python training/train_domain.py price 2>&1 | tee logs/train_price.log             # single-domain bundle
./training/run_fm_15m.sh                                                                    # 15-min pre-train + fine-tune
```

`RES15=1` switches the multi-domain scripts to 15-minute resolution; `INIT_DIR` / `OUT_DIR`
override the input/output bundle. Each script's docstring lists its options.

## Evaluation

```bash
.venv/bin/python evaluation/eval_openstef_vs_fm.py              # FM vs OpenSTEF-XGBoost vs Chronos-2
.venv/bin/python evaluation/eval_national_vs_eredes.py          # national series vs E-Redes' own forecast
.venv/bin/python evaluation/eval_fm_intrafeb.py                 # CP4: FM vs v1.00 vs Chronos
```

Outputs go to `evaluation/results/`. Scripts that take a bundle name accept archived
ones as `archive/<name>` (e.g. `archive/fm_v2`).

## Demo and checks

```bash
./demo/menu.sh                                  # interactive menu (guided demo, day forecast, grid data)
./demo/forecast_day.sh 2026-05-12 national_wind # hourly profile of one domain
.venv/bin/python tests/test_api_smoke.py        # hits every domain of a running API
.venv/bin/python tests/baseline/api_baseline.py check   # API responses vs saved snapshot
```

## Data

Everything lives in `data/` (gitignored). `src/fm/paths.py` defines where each folder is.
`data_pipeline/` rebuilds it from the public sources (these scripts are not included in
this copy; the table below still describes the layout `paths.py` expects):

```bash
data_pipeline/regenerate.sh                     # all steps, resumable (ERA5 needs ~/.cdsapirc)
.venv/bin/python data_pipeline/check_data.py    # files, units, and node lists vs models/*/node_ids.npy
```

| Folder | Source | Script |
|---|---|---|
| `data/eredes/` | [E-Redes open data portal](https://e-redes.opendatasoft.com) | `fetch_eredes.py` — consumption per postal code, substation load, EV charging, national series, PTD and network characteristics (CSV) |
| `data/weather/` | ERA5-Land reanalysis (Copernicus CDS, `cdsapi`), hourly, 0.1° | `fetch_weather.py` — nearest land cell per CP4; the day-ahead forecast comes from ECMWF IFS via Open-Meteo: `.venv/bin/python -m fm.weather_forecast --refit-bias` |
| `data/price/` | OMIE day-ahead marginal price, Portugal | `fetch_price.py` — hourly, 2020 onward (15-min prices since Oct 2025 averaged to the hour) |
| `data/ctt_postal_codes/` | Portuguese postal codes with coordinates (GeoNames `PT.zip`) | `fetch_postal_codes.py` — CP7 → lat/lon → concelho/distrito |
| `data/processed/` | built from the folders above | `build_processed.py` (script version of `notebooks/preprocessing.ipynb`) |

The E-Redes portal has changed since the models were trained. `fetch_eredes.py` rebuilds
the files whose datasets were split, renamed or removed (Feb-2024 postal-code consumption,
quarterly UPAC, service-continuity columns); its docstring lists each one.
`notebooks/data_manipulation.ipynb` documents an alternative ERA5 route through Destination Earth.

## License

Released under the [MIT License](../LICENSE), © 2026 INESC TEC.
