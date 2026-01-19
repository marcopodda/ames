# Functional group predictor (AMES dataset)

Tested with Pytorch 2.9, CUDA-toolkit 12.8 (should run seemlessly w/cpu)


## Requirements

- python >= 3.13
- `uv` (from [here](https://docs.astral.sh/uv/getting-started/installation/))

## Installation

1. Clone repo and `cd` inside the root folder.

2. Run:

```
uv sync
```

3. Edit the `.env` file and set the `DATA_DIR`, `CONFIG_DIR`, and `LOG_DIR` variables:
- `DATA_DIR` is the path to the directory containing the `ames` folder, which itself contains a `raw` folder with the .csv data files.
- `CONFIG_DIR` is the path to the directory where the Hydra configs are placed.
- `LOG_DIR` is the path to the directory which will contain the results of training and evaluation.

## Running

Ensure you are in the correct virtual environment. From the root directory, run:

```
source .venv/bin/activate
```
Then, to train, use:

```
ames-train [OPTIONS]
```

`[OPTIONS]` must be expressed in Hydra syntax. E.g. to run hyperparameter optimization:

```
ames-train tuner=optuna
```

Results will be placed in the `LOG_DIR` directory that you set up in the `.env` file.

To evaluate, use:

```
ames-eval ckpt_path=[PATH_TO_CKPT]
```