# Energy PTFM

A foundational model for energy trained on Portuguese data. Developed at INESC TEC.

## Summary

Energy PTFM is a spatio-temporal Transformer, written in PyTorch, that makes day-ahead forecasts for the Portuguese electricity grid. It is trained only on publicly available data.

- **Learns across time and space.** Each grid node learns from its own last 14 days and from the rest of the grid, through factorised temporal and spatial attention.
- **One architecture, any target.** The first input channel is the series to forecast. The other ten are known covariates: nine weather variables and the OMIE price.
- **Trains in two phases.** Masked-autoencoder pre-training first, then supervised multi-domain fine-tuning.
- **Forecasts day-ahead.** 24 hourly values, or 96 at 15-minute resolution, across about 20 forecast domains.

## Documentation

| Document                                                                   | What it covers                                                                                                                                       |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| [energy_ptfm.md](energy_ptfm.md)                                           | Technical documentation: architecture, training, checkpoints, datasets and covariates, forecast domains, API endpoint reference and request examples |
| [EnergyPTFM-Backend-Architecture.pdf](EnergyPTFM-Backend-Architecture.pdf) | A visual walkthrough of the architecture, training, checkpoints, Python libraries used, request routing and the API endpoints                        |

Jump straight to a section of the technical documentation:

- [Architecture](energy_ptfm.md#architecture), [Training](energy_ptfm.md#training) and [Checkpoints](energy_ptfm.md#checkpoints)
- [Datasets used](energy_ptfm.md#1-datasets-used): sources, E-Redes datasets, covariates and data coverage
- [Forecast domains](energy_ptfm.md#2-forecast-domains) and [Subdomains](energy_ptfm.md#3-subdomains)
- [Endpoint reference](energy_ptfm.md#endpoint-reference) and [Examples](energy_ptfm.md#examples)
- [Grid analysis](energy_ptfm.md#grid-analysis) (prototype)

## Data

Every dataset used is publicly available (see more details on [energy_ptfm.md](energy_ptfm.md)):

- **[E-Redes open data](https://e-redes.opendatasoft.com):** every forecast target except price, plus static node features and grid data.
- **[ERA5-Land](https://cds.climate.copernicus.eu)** (Copernicus): historical weather covariates.
- **ECMWF IFS** via [Open-Meteo](https://open-meteo.com): future weather covariates at forecast time.
- **[OMIE](https://www.omie.es):** day-ahead price for the Portuguese zone.
- **[GeoNames](https://download.geonames.org/export/zip/PT.zip):** postal-code coordinates.
