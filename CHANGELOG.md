# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `neurophm experiment` runs a configuration file and leaves a folder with every parameter, the measures and the environment. A run that is cut goes on when the same order is repeated.
- `neurophm runs` lists the runs and notices the ones whose process died, and `neurophm components` lists the names that a configuration can use.
- `configs/demo.toml` runs the whole path in small, without a GPU: invented bearings, a few steps of pretraining, a line on the vibration level, an exported model and its answer for a new bearing.
- The alarm, and the remaining life after it, with a lower bound calibrated on bearings that the model has not seen.
- Exported models that work without PyTorch and repeat their own self-test when they are loaded.
- The common format for datasets, the fixed splits of the public ones and a generator of bearings that wear out.
- `neurophm download` and `neurophm convert` for seven public datasets: IMS, FEMTO, XJTU-SY, HUST, UORED-VAFCLS, five trials of Paderborn LDM and C-MAPSS. Both go on where they were cut, and no file is opened before its SHA-256 has been checked.
- A card for each dataset, in Spanish: its terms, its citation, what is wrong with it and what it is not good for.
- Two encoders (a patch transformer and a GRU) and two objectives without labels (a masked autoencoder and the prediction of later representations).
- Checks of format, types, tests, security, licences and the whole path in every pull request.
