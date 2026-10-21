# Energy PTFM - INESC TEC - Technical Documentation

A foundational model for energy trained on Portuguese data. Developed at INESC TEC.

### Architecture

| Step              | What happens                                                                                                                                                                                                                                                                                                                                                          | Shape                                         |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| Input             | 14 days (336 hours) of history for N grid nodes: the target, 9 weather variables and the OMIE price (§1.3)                                                                                                                                                                                                                                                            | `[B, N, T, 11]`, T = 336 h (or 1344 × 15 min) |
| Normalise         | Each node's target is z-scored with its training statistics. Then the target is z-scored again over the context window. Covariates use global statistics                                                                                                                                                                                                              | same                                          |
| Patch             | The window is cut into 14 non-overlapping one-day patches                                                                                                                                                                                                                                                                                                             | `[B, N, 14, patch_len·11]`                    |
| Embed             | A linear layer turns each patch into a vector of size `d_model` (D), its **patch embedding**. Values stay continuous: they are never quantised into a fixed vocabulary of bins, as Chronos does. Learned embeddings for hour, day-of-week and month are added (the only discrete inputs), plus a per-node embedding of lat/lon and the 7 static features (small MLPs) | `[B, N, 14, D]`                               |
| Encode            | Stack of spatio-temporal blocks. Each block runs temporal self-attention across a node's 14 patches, then spatial self-attention across nodes at each patch. Blocks are pre-norm, with a dense Feed Forward Network (FFN) or a Mixture-of-Experts FFN                                                                                                                 | `[B, N, 14, D]`                               |
| Future covariates | Known weather and price for the forecast day are averaged over the horizon, projected to a vector of size D, and added to each node's 14 patch embeddings                                                                                                                                                                                                             | `[B, N, 14, D]`                               |
| Forecast head     | A learned query attention-pools the 14 patch embeddings, then an MLP outputs the horizon                                                                                                                                                                                                                                                                              | `[B, N, 24]` (or 96 for 15-min variants)      |
| Output            | Both normalisations are undone                                                                                                                                                                                                                                                                                                                                        | kWh, or EUR/MWh for price                     |

### Training

1. **Self-supervised pre-training (masked autoencoder).** 50% of the patches in time and 20% of the nodes are masked. A light 2-layer decoder reconstructs them, and the target channel counts 5× in the loss. The hourly encoder (`shared_v2`) was pre-trained on CP4, CP7, substation, EV and national PV/wind/hydro series. The 15-minute encoder (`shared_v2_15m`) was pre-trained on the 15-minute substation and national series. Both ran 20k steps with AdamW, LR 3e-4 and gradient accumulation 8.
2. **Supervised multi-domain fine-tuning.** The encoder starts from the pre-trained weights. Each batch holds one domain, and domains are sampled in proportion to √(windows × nodes), with a floor so single-node national series still get trained. The loss is Huber on the normalised target. The head trains first with the encoder frozen, then the encoder trains at 0.1× the head's learning rate. The checkpoint kept is the one with the best mean MASE across domains, weighted by the sampling weights, where MASE is measured against a one-week seasonal naïve forecast.

### Checkpoints

| Checkpoint | Resolution | d_model / blocks                    | Params | Initialised from                                      | Serves                                                                                  |
| ---------- | ---------- | ----------------------------------- | ------ | ----------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `fm_v1`    | hourly     | 640 / 8                             | 87 M   | `shared_v2`                                           | substation load, EV charging, national PV / wind / hydro, and `POST /forecast/series`   |
| `fm_moe`   | hourly     | 640 / 8, MoE with 4 experts, top-2  | 245 M  | `shared_v2`; the dense FFN is copied into each expert | national consumption by voltage level, market / special production, cogeneration, other |
| `fm_15m`   | 15 min     | 640 / 8                             | 88 M   | `shared_v2_15m`                                       | all `*_15m` domains                                                                     |
| `v1.00`    | hourly     | 512 / 6, 12 h patches, flatten head | 49 M   | its own pre-training on postal-code consumption       | `cp4_consumption`                                                                       |
| `price`    | hourly     | 512 / 6                             | 43 M   | trained from scratch                                  | `price`                                                                                 |

## 1. Datasets Used

Every dataset outlined below is publicly available.

### 1.1 Sources

| Source                     | What it is                                                                                                                    | Where to get it                                              |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| **E-Redes open data**      | Consumption, load and grid data from the Portuguese distribution system operator. Provides every forecast target except price | <https://e-redes.opendatasoft.com>                           |
| **ERA5-Land** (Copernicus) | Hourly weather reanalysis on a 0.1° grid, used as weather covariates for history and training                                 | <https://cds.climate.copernicus.eu>                          |
| **ECMWF IFS** forecast     | Weather forecast, used as future weather covariates when forecasting. Bias-corrected against ERA5-Land                        | <https://open-meteo.com>. Open-Meteo API                     |
| **OMIE**                   | Day-ahead marginal electricity price, Portuguese zone. A covariate for every domain and the target of the `price` domain      | <https://www.omie.es>, daily `marginalpdbc_YYYYMMDD.1` files |
| **GeoNames**               | Portuguese postal codes with coordinates (CC BY 4.0). Places each postal code on the map and matches it to weather            | <https://download.geonames.org/export/zip/PT.zip>            |

### 1.2 E-Redes datasets used

Each dataset is listed by its ID in the E-Redes portal. To download one as CSV: `https://e-redes.opendatasoft.com/api/explore/v2.1/catalog/datasets/<id>/exports/csv`

**Used for forecasting domains**

| E-Redes dataset                                                                                                | Resolution                            | Feeds domain                                                        |
| -------------------------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------- |
| `consumos_horario_codigo_postal`                                                                               | hourly, per CP4 (Nov 2022 – Sep 2023) | `cp4_consumption`                                                   |
| `consumoshorariocodigopostal1000a2000` … `7401a8970` (12 range datasets) + `consumoshorariocodigopostaloutros` | hourly, per CP7 (Feb 2024 only)       | `cp4_consumption` (Feb 2024, summed to CP4) and pre-training        |
| `diagrama_carga_subestacao_01_a_07`, `_08_a_10`, `_11_a_12`, `_13_a_15`, `_16_a_18`                            | 15 min, per substation                | `substation_load`, `substation_load_15m`                            |
| `consumo_horario_mobilidade_eletrica_01_a_10`, `_11_a_18`                                                      | hourly, per parish                    | `ev_consumption` (summed to municipality)                           |
| `consumo-total-nacional`                                                                                       | 15 min, national                      | `national_cons_*`                                                   |
| `energia-injetada-na-rede-de-distribuicao`                                                                     | 15 min, national                      | `national_pv/wind/hydro`, `national_cogeneration`, `national_other` |
| `energia-produzida-total-nacional`                                                                             | 15 min, national                      | `national_prod_*`                                                   |

**Context and static features: node characteristics used as model inputs**

| E-Redes dataset                                          | Used for                                           |
| -------------------------------------------------------- | -------------------------------------------------- |
| `02-consumos-faturados-por-codigo-postal-ultimos-5-anos` | yearly billed consumption per CP4                  |
| `8-total-upac-mensal` (rebuilt as quarterly)             | self-consumption PV (UPAC) count and power per CP4 |
| `20-caracterizacao-pes-contrato-ativo`                   | number of delivery points (CPEs)                   |
| `21-contadores-de-energia`                               | smart-meter share                                  |
| `postos_carregamento_ves`                                | EV charging stations per municipality              |

**Grid analysis: `/grid/*` endpoints only (prototype)**

| E-Redes dataset                                                            | Used for                                           |
| -------------------------------------------------------------------------- | -------------------------------------------------- |
| `carga-na-subestacao`                                                      | substation installed and guaranteed (N-1) capacity |
| `capacidade-rececao-rnd`                                                   | hosting capacity for new connections               |
| `caracteristicas-da-rede`                                                  | network characteristics                            |
| `12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico` | SAIDI / SAIFI reliability                          |
| `postos-transformacao-distribuicao`                                        | the 72k MV/LV transformers (PTD level)             |

> The E-Redes portal changed after the models were trained. Some datasets were split, renamed or removed: the Feb-2024 CP4/CP7 consumption, quarterly UPAC, and the service-continuity columns.

### 1.3 Covariates

Every domain uses the same input channel layout:

| Channel | Content                                                                                                              |
| ------- | -------------------------------------------------------------------------------------------------------------------- |
| 0       | target series                                                                                                        |
| 1–9     | weather: `t2m`, `d2m` (°C), `ssrd` (W/m²), `u10`, `v10` (m/s), `tp` (mm/h), `sp` (hPa), `rh` (%), `wind_speed` (m/s) |
| 10      | OMIE price (EUR/MWh). Set to zero in the `price` domain so the future price can't leak into the input                |

Static features per node: `total_cpes`, `smart_meter_pct`, `upac_power_kw`, `upac_count`, `ev_station_count`, `lat`, `lon`.

How weather is matched to each node:

- **CP4:** nearest ERA5-Land grid cell to the postal-code centroid.
- **Substations:** weather of the CP4 they map to.
- **EV municipalities:** weather of a representative CP4.
- **National series:** national mean.

At inference time, future weather comes from the ECMWF IFS forecast.

### 1.4 Data coverage

The model needs 14 days (336 h) of history before the forecast start. If you ask for a date later than the last observation, the API uses **the same dates from an earlier year** as context. The response then shows `context.context_years_back > 0`.

| Domain group                             | Observed history on the server                    |
| ---------------------------------------- | ------------------------------------------------- |
| `cp4_consumption`                        | Nov 2022 – Sep 2023, plus Feb 2024                |
| `substation_load`, `substation_load_15m` | Mar 2025 – 28 Apr 2026                            |
| `ev_consumption`                         | Feb 2025 – Jan 2026                               |
| `national_*`                             | 2023 onward, updated to late Apr / early May 2026 |
| `price`                                  | 2020 onward, updated to mid-May 2026              |

---

## 2. Forecast Domains

A **domain** is one variable the model can forecast, over a set of **nodes**. Every forecast is **day-ahead**:

- hourly domains return 24 values;
- `*_15m` domains return 96 values (24 h at 15-minute steps).

| Domain                                  | What it is                                               | Nodes                                            | Count | Unit    | Served by          |
| --------------------------------------- | -------------------------------------------------------- | ------------------------------------------------ | ----- | ------- | ------------------ |
| `cp4_consumption`                       | electricity consumption per 4-digit postal code          | CP4 codes (`1000`, `4475`, …)                    | 465   | kWh     | `v1.00`            |
| `substation_load`                       | load on each HV/MV substation                            | substation codes (`0101S5000600`, …)             | 390   | kWh     | `fm_v1`            |
| `ev_consumption`                        | EV charging energy per municipality                      | concelho names, lowercase (`lisboa`, `porto`, …) | 276   | kWh     | `fm_v1`            |
| `national_pv`                           | national photovoltaic injection                          | `PT`                                             | 1     | kWh     | `fm_v1`            |
| `national_wind`                         | national wind injection                                  | `PT`                                             | 1     | kWh     | `fm_v1`            |
| `national_hydro`                        | national hydro injection                                 | `PT`                                             | 1     | kWh     | `fm_v1`            |
| `national_cons_*`, `national_prod_*`, … | national consumption and production breakdown (see §3)   | `PT`                                             | 1     | kWh     | `fm_moe` / derived |
| `*_15m`                                 | 15-minute versions of the substation and national series | see §3.3                                         |       | kWh     | `fm_15m`           |
| `price`                                 | OMIE day-ahead wholesale price, Portugal                 | `PT`                                             | 1     | EUR/MWh | `price`            |

The **Served by** column names the checkpoint (see [Checkpoints](#checkpoints)).

Details:

- `cp7_consumption`: 56k CP7 nodes, but only February 2024, so it is used only for pre-training.

## 3. Subdomains

### 3.1 National consumption by voltage level

These come from `consumo-total-nacional`. The levels are network voltage levels (LV/MV/HV/VHV), not tariff classes.

| Domain                 | Series                                    | Source                                                                                     |
| ---------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------ |
| `national_cons_low`    | Low Voltage / BT                          | `fm_moe`                                                                                   |
| `national_cons_medium` | Medium Voltage / MT                       | **seasonal naïve**. Currently, on held-out data the PTFM performs worse than this baseline |
| `national_cons_high`   | High Voltage / AT                         | `fm_moe`                                                                                   |
| `national_cons_very`   | Very High Voltage / MAT                   | `fm_moe`                                                                                   |
| `national_cons_total`  | **derived**: hourly sum of the four above | derived                                                                                    |

### 3.2 National production

| Domain                  | Series                                                           | Source   |
| ----------------------- | ---------------------------------------------------------------- | -------- |
| `national_prod_market`  | production in the market (ordinary) regime                       | `fm_moe` |
| `national_prod_special` | production in the special regime (PRE: renewables, cogeneration) | `fm_moe` |
| `national_prod_total`   | **derived**: `market + special`                                  | derived  |
| `national_pv`           | photovoltaic injection                                           | `fm_v1`  |
| `national_wind`         | wind injection                                                   | `fm_v1`  |
| `national_hydro`        | hydro injection                                                  | `fm_v1`  |
| `national_cogeneration` | cogeneration injection                                           | `fm_moe` |
| `national_other`        | other technologies                                               | `fm_moe` |

### 3.3 15-minute domains

These are served by one 15-minute model, `fm_15m`, trained on the raw 15-minute E-Redes data. They return 96 values per day. Each one uses a reduced set of covariates.

| Domain                    | Nodes                                             | Covariates used            |
| ------------------------- | ------------------------------------------------- | -------------------------- |
| `substation_load_15m`     | 389 substations (same codes as `substation_load`) | `t2m`, `rh`                |
| `national_wind_15m`       | `PT`                                              | `u10`, `v10`, `wind_speed` |
| `national_pv_15m`         | `PT`                                              | `ssrd`, `t2m`              |
| `national_hydro_15m`      | `PT`                                              | `tp`                       |
| `national_cons_total_15m` | `PT`                                              | `t2m`, `rh`                |

### 3.4 Spatial levels

- **CP4 → concelho / distrito:** `GET /forecast/location/{name}/{start}` sums the CP4 forecasts of a location. The response's `coverage` field is the share of that location's CP4s the model knows. `GET /locations` lists the queryable locations.
- **Substation → PTD:** `GET /grid/ptd` estimates load on the 72k MV/LV transformers from the forecasts. This is indicative only: per-PTD load is not measured, and the estimate was validated only against CP4 totals.

## Examples

All examples shared below use the following endpoint to interact with the Energy PTFM (only available on an internal network at INESC TEC for now):

```
http://10.61.14.109:8000

For this document, we define BASE = http://10.61.14.109:8000
```

Interactive documentation (Swagger) lives at `http://10.61.14.109:8000/docs`. For a quick introduction to the domains available, run:

```
GET $BASE/domains
```

### Endpoint reference

**Service and metadata**

| Method | Path         | Parameters                           | Returns                                                                                    |
| ------ | ------------ | ------------------------------------ | ------------------------------------------------------------------------------------------ |
| GET    | `/health`    | none                                 | status, loaded checkpoints, and source / unit / node count per domain                      |
| GET    | `/domains`   | none                                 | every served domain with its source, unit, `pred_len` and full node list                   |
| GET    | `/locations` | `domain` (default `cp4_consumption`) | concelhos and distritos you can query by name, with how many of their CP4s the model knows |

**Forecasts**

| Method | Path                                         | Parameters                                                                                                           | Returns                                                   |
| ------ | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| GET    | `/forecast/domain/{domain}/{forecast_start}` | `node` (repeatable; omit for all nodes)                                                                              | day-ahead forecast for one domain                         |
| GET    | `/forecast/all`                              | `forecast_start`, `domain` (repeatable; omit for all), `include_cp4_v100` (default `true`)                           | every domain in one response, keyed by domain             |
| GET    | `/forecast/location/{name}/{forecast_start}` | `level` (`concelho` or `distrito`; omit to try concelho first), `domain` (default `cp4_consumption`)                 | CP4 forecasts summed over a named place, with `coverage`  |
| POST   | `/forecast/series`                           | JSON body: `values`, `freq` (`"15min"` default or `"1h"`), `context_end`, `pred_len` (≤ 24), `covariates` (optional) | hourly forecast of a series you send; uses no stored data |

**Grid analysis** (prototype; all built on the `substation_load` forecast; see [Grid analysis](#grid-analysis) below)

| Method | Path                       | Parameters                                                                                                                                        | Returns                                                                                          |
| ------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| GET    | `/grid/headroom`           | `forecast_start`, `top` (20), `sort_by` (descending: `priority`, `loading_firm_pct`, `headroom_firm_MVA`, `hosting_capacity_MVA`, `saidi_mt_min`) | per-substation peak, loading, headroom, hosting capacity, reliability and reinforcement priority |
| GET    | `/grid/expansion`          | `forecast_start`, `cagr` (0.019), `horizon` (10 years), `top` (20)                                                                                | the year each substation's peak exceeds its firm / thermal capacity at that growth rate          |
| GET    | `/grid/maintenance/{node}` | `forecast_start`, `duration_hours` (4)                                                                                                            | lowest-load maintenance window for one substation: day-ahead, and the recurring weekly one       |
| GET    | `/grid/ptd`                | `forecast_start`, `top` (20), `sort_by` (`loading_pct`, `headroom_kva`, `clients`, `peak_load_kva`)                                               | estimated stress per MV/LV transformer (PTD) and reverse-flow risk. Indicative only              |
| GET    | `/grid/ptd/validate`       | none                                                                                                                                              | how well summed PTD estimates match measured CP4 load                                            |

**Legacy** (CP4 only, `v1.00` model; kept for older client implementations, will be deprecated)

| Method | Path                         | Parameters                                | Returns                                                                                        |
| ------ | ---------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------------- |
| GET    | `/forecast/{forecast_start}` | `cp4` (repeatable)                        | same as `cp4_consumption`, but records use `cp4` / `predicted_kwh` instead of `node` / `value` |
| POST   | `/forecast`                  | JSON body: `forecast_start`, `cp4` (list) | same as above                                                                                  |

### Examples per domain

Every forecast route has the form `GET /forecast/domain/{domain}/{forecast_start}`.

- `forecast_start` is an ISO-8601 timestamp.
- To choose nodes, use `node=…`.
- URL-encode names that contain spaces or accents, e.g. `porto%20de%20m%C3%B3s`.

Every response has the same structure:

```json
{
	"domain": "substation_load",
	"source": "fm_v1",
	"unit": "kWh",
	"forecast_start": "2026-05-12T00:00:00Z",
	"n_nodes": 1,
	"n_hours": 24,
	"context": {
		"start": "...",
		"context_start": "...",
		"context_end": "...",
		"context_years_back": 1
	},
	"predictions": [
		{
			"datetime_utc": "2026-05-12 00:00:00+00:00",
			"node": "1106S5025800",
			"value": 6820.6953,
			"unit": "kWh"
		}
	]
}
```

### Spatial domains

```bash
# CP4 consumption — Lisbon centre and Matosinhos postal codes
curl -s "$BASE/forecast/domain/cp4_consumption/2024-02-15T00:00:00Z?node=1000&node=4475" | jq

# Substation load — one substation (Central Tejo, Lisboa)
curl -s "$BASE/forecast/domain/substation_load/2026-04-20T00:00:00Z?node=1106S5025800" | jq

# EV charging — Lisboa and Porto
curl -s "$BASE/forecast/domain/ev_consumption/2026-01-20T00:00:00Z?node=lisboa&node=porto" | jq
```

### National production

```bash
curl -s "$BASE/forecast/domain/national_pv/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_wind/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_hydro/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_prod_market/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_prod_special/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_prod_total/2026-04-20T00:00:00Z" | jq      # derived
curl -s "$BASE/forecast/domain/national_cogeneration/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_other/2026-04-20T00:00:00Z" | jq
```

### National consumption

```bash
curl -s "$BASE/forecast/domain/national_cons_low/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_cons_medium/2026-04-20T00:00:00Z" | jq      # seasonal naïve
curl -s "$BASE/forecast/domain/national_cons_high/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_cons_very/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_cons_total/2026-04-20T00:00:00Z" | jq      # derived
```

### 15-minute domains

```bash
curl -s "$BASE/forecast/domain/substation_load_15m/2026-04-20T00:00:00Z?node=1106S5025800" | jq
curl -s "$BASE/forecast/domain/national_wind_15m/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_pv_15m/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_hydro_15m/2026-04-20T00:00:00Z" | jq
curl -s "$BASE/forecast/domain/national_cons_total_15m/2026-04-20T00:00:00Z" | jq
```

### Price

```bash
curl -s "$BASE/forecast/domain/price/2026-05-12T00:00:00Z" | jq
```

### Other ways to request forecasts

```bash
# every domain at once (omit forecast_start → right after each domain's last observation)
curl -s "$BASE/forecast/all?forecast_start=2026-04-20T00:00:00Z" | jq '.domains | keys'

# a subset of domains
curl -s "$BASE/forecast/all?forecast_start=2026-04-20T00:00:00Z&domain=national_wind&domain=price" | jq

# CP4 consumption summed over a municipality or district
curl -s "$BASE/forecast/location/Lisboa/2024-02-15T00:00:00Z" | jq
curl -s "$BASE/forecast/location/Porto/2024-02-15T00:00:00Z?level=distrito" | jq

# your own series (stateless; hourly output; ideally 336 h of context)
curl -s -X POST "$BASE/forecast/series" -H 'Content-Type: application/json' -d '{
  "values": [120.5, 118.2, 130.0, 125.1, 119.8, 122.4],
  "freq": "1h", "context_end": "2026-05-11T23:00:00Z", "pred_len": 24
}' | jq
```

### Grid analysis

> **Prototype.** The `/grid/*` endpoints are at a prototype stage. Their parameters, response fields and scoring may change, and their outputs have not been validated against real planning decisions.

These endpoints combine the `substation_load` forecast with the grid datasets in §1.2 (substation capacity, hosting capacity, SAIDI / SAIFI, PTDs). They are planning aids built on top of the forecast. They are not model outputs in their own right.

```bash
# Substations most at risk tomorrow: top 10 by reinforcement priority
curl -s "$BASE/grid/headroom?top=10" | jq

# ...or the most loaded relative to firm (N-1) capacity on a given day
curl -s "$BASE/grid/headroom?forecast_start=2026-04-20T00:00:00Z&sort_by=loading_firm_pct&top=10" | jq

# Which substations saturate within 10 years at 1.9 %/year load growth
curl -s "$BASE/grid/expansion?cagr=0.019&horizon=10&top=10" | jq

# Best 6-hour maintenance window for one substation
curl -s "$BASE/grid/maintenance/0911S5007700?duration_hours=6" | jq

# Most loaded MV/LV transformers (indicative), and the aggregate validation behind them
curl -s "$BASE/grid/ptd?top=10&sort_by=loading_pct" | jq
curl -s "$BASE/grid/ptd/validate" | jq
```

How to read the main fields:

| Field                                            | Meaning                                                                                                                                                                                |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `peak_MVA`, `peak_MVA_p90`                       | forecast daily peak, and its pessimistic (P90) value                                                                                                                                   |
| `guaranteed_MVA`, `installed_MVA`                | firm (N-1) capacity and total installed transformer capacity                                                                                                                           |
| `loading_firm_pct`, `loading_thermal_pct`        | peak as a % of firm and of installed capacity. Above 100 means overloaded                                                                                                              |
| `headroom_firm_MVA`                              | firm capacity minus peak. Negative means already over firm capacity                                                                                                                    |
| `hosting_capacity_MVA`                           | room for new connections. `0` blocks new EV / PV connections (`hosting_blocked` in `/grid/expansion`)                                                                                  |
| `saidi_mt_min`, `saifi_mt`                       | MV outage minutes and outage count per customer per year                                                                                                                               |
| `priority`                                       | 0–1 reinforcement score: 50% P90 firm loading, 30% lack of hosting capacity, 20% SAIDI. Higher means reinforce sooner                                                                  |
| `years_to_firm`, `firm_saturation_year`          | (`/grid/expansion`) years until the projected peak exceeds firm capacity. `0` means it already does                                                                                    |
| `best_window_day_ahead`, `best_window_recurring` | (`/grid/maintenance`) lowest-load window in the day-ahead forecast, and in the median weekly profile of the last 8 weeks. `weekday` is in Portuguese (`Seg` = Monday … `Dom` = Sunday) |

### Tips

```bash
# list every served domain with its source, unit and number of nodes
curl -s $BASE/domains | jq -r 'to_entries[] | "\(.key)\t\(.value.source)\t\(.value.unit)\t\(.value.n_nodes)"'

# hourly profile as plain text
curl -s "$BASE/forecast/domain/national_wind/2026-04-20T00:00:00Z" | jq -r '.predictions[] | "\(.datetime_utc[11:16])  \(.value|round)"'

# export to CSV
curl -s "$BASE/forecast/domain/cp4_consumption/2024-02-15T00:00:00Z?node=1000" \
  | jq -r '(["datetime_utc","node","value"]|@csv), (.predictions[] | [.datetime_utc,.node,.value] | @csv)'
```
