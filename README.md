# Energy PTFM

A foundational model for energy forecast trained on Portuguese data. Developed at INESC TEC.

## Summary

Energy PTFM is a spatio-temporal Transformer, written in PyTorch, that makes day-ahead forecasts for the Portuguese electricity grid. It is trained only on publicly available data.

- **Learns across time and space.** Each grid node learns from its own last 14 days and from the rest of the grid, through factorised temporal and spatial attention.
- **One architecture, any target.** The first input channel is the series to forecast. The other ten are known covariates: nine weather variables and the OMIE price.
- **Trains in two phases.** Masked-autoencoder pre-training first, then supervised multi-domain fine-tuning.
- **Forecasts day-ahead.** 24 hourly values, or 96 at 15-minute resolution, across about 20 forecast domains.

## Documentation

| Document                                                   | What it covers                                                                                                                                       |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| [energy_ptfm.md](energy_ptfm.md)                           | Technical documentation: architecture, training, checkpoints, datasets and covariates, forecast domains, API endpoint reference and request examples |
| [EnergyPTFM-Architecture.pdf](EnergyPTFM-Architecture.pdf) | A visual walkthrough of the architecture, training, checkpoints, Python libraries used, request routing and the API endpoints                        |
| [energy-ptfm-main/README.md](energy-ptfm-main/README.md)   | How to install, run, train and evaluate the model from source                                                                                        |

Jump straight to a section of the technical documentation:

- [Architecture](energy_ptfm.md#architecture), [Training](energy_ptfm.md#training) and [Checkpoints](energy_ptfm.md#checkpoints)
- [Datasets used](energy_ptfm.md#1-datasets-used): sources, E-Redes datasets, covariates and data coverage
- [Forecast domains](energy_ptfm.md#2-forecast-domains) and [Subdomains](energy_ptfm.md#3-subdomains)
- [Endpoint reference](energy_ptfm.md#endpoint-reference) and [Examples](energy_ptfm.md#examples)
- [Grid analysis](energy_ptfm.md#grid-analysis) (prototype)

## Code

The model's source code lives in [`energy-ptfm-main/`](energy-ptfm-main). It holds the PyTorch model, the FastAPI forecast service, the training and evaluation scripts, demos, tests and notebooks. Its [README](energy-ptfm-main/README.md) covers setup, running the API (locally or with Docker), training, evaluation and the expected data layout.

```
energy-ptfm-main/
  src/fm/        model, datasets, forecast domains, predictors, grid analysis and the API (fm.api:app)
  training/      MAE pre-training, multi-domain fine-tuning, single-domain training, calibration
  evaluation/    benchmarks against Chronos, OpenSTEF and E-Redes' own forecasts
  experiments/   one-off analyses and what-if scenarios
  demo/          interactive menu and day-forecast scripts
  tests/         API smoke test and response snapshots
  notebooks/     preprocessing, ERA5 access, Chronos fine-tuning, legacy pre-train / fine-tune
  docs/          a copy of energy_ptfm.md
```

Model checkpoints (`models/`) and datasets (`data/`) are not included in this repository.

## Data

Every dataset used is publicly available (see more details on [energy_ptfm.md](energy_ptfm.md)):

- **[E-Redes open data](https://e-redes.opendatasoft.com):** every forecast target except price, plus static node features and grid data.
- **[ERA5-Land](https://cds.climate.copernicus.eu)** (Copernicus): historical weather covariates.
- **ECMWF IFS** via [Open-Meteo](https://open-meteo.com): future weather covariates at forecast time.
- **[OMIE](https://www.omie.es):** day-ahead price for the Portuguese zone.
- **[GeoNames](https://download.geonames.org/export/zip/PT.zip):** postal-code coordinates.

## License

The source code in [`energy-ptfm-main/`](energy-ptfm-main) is released under the [MIT License](LICENSE), © 2026 INESC TEC.
