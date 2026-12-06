# California Housing Price Prediction

Estimate the **1990 median home value of a California census block group** from nine housing, location, and income inputs. The project includes a reproducible model comparison, a command-line predictor, and a local browser demo backed by the same LightGBM ensemble.

## Results

On the historical split, the final two-model ensemble achieved a **$24,378.36 MAE** and **0.8715 R²**. All three approaches below were fit on 16,495 training rows and evaluated on the same 4,145 held-out rows.

| Model | MAPE ↓ | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: | ---: |
| Training median baseline | 52.93% | $88,265.16 | $118,216.54 | −0.0526 |
| Earlier five-model ensemble | 12.94% | $25,005.07 | $42,510.55 | 0.8639 |
| Final two-model ensemble | **12.68%** | **$24,378.36** | **$41,311.05** | **0.8715** |

In five-fold cross-validation, the final ensemble achieved **12.26% MAPE**, **$23,775.16 MAE**, **$40,839.96 RMSE**, and **0.8747 R²** across 20,640 held-out predictions. The fold-specific training median baseline had a **$88,361.39 MAE**.

MAE measures the average absolute dollar error. MAPE averages absolute percentage errors, and RMSE gives larger dollar errors more weight. R² measures how much target variation the predictions explain relative to predicting the mean.

The historical split was used in earlier experiments. In that split, 2,248 test rows share rounded coordinates with training rows. The shuffled folds also allow nearby or same-coordinate areas to appear in both subsets. These scores describe prediction within this dataset. Performance on geographically separate areas or newer data remains unmeasured.

## Run locally

From the repository root, use Python 3.14. The commands were verified on Apple Silicon macOS with Python 3.14.8. On macOS, install the OpenMP runtime with `brew install libomp` if LightGBM reports that it cannot find `libomp`. [LightGBM Python package setup](https://github.com/lightgbm-org/LightGBM/tree/v4.7.0/python-package#install-from-pypi)

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python model/fetch_data.py
python model/step_01_check_data.py
python model/step_03_train_model.py
python model/predict_house_price.py --demo
python web/server.py --port 0 --open
```

Training took about 1 minute and 15 seconds on the verification Mac. The server prints its local address. Select **Try example** to run the built-in prediction in your browser. The verified example returned **$382,931.03** in both the browser and the terminal. Press `Ctrl+C` to stop the server. On macOS, you can also double-click [Start Web App.command](web/Start%20Web%20App.command) after setup and training. Run the terminal predictor without `--demo` for interactive input.

## Reproduce the evaluation

After downloading the dataset, run either evaluation from the repository root with the virtual environment active.

```bash
python model/step_02_compare_models.py
python model/step_02_compare_models.py --cross-validation
```

The first command recreates the original split using the checked-in test row positions. The second uses five shuffled folds with seed `42` and computes metrics across one held-out prediction per row. Each fit learns preprocessing and nearby-price features from its training rows. During training, the neighbor search excludes each row's own price.

The saved demo bundle is fit on all 20,640 rows. Evaluation fits separate models so the reported scores come from predictions on rows outside each fit. Generate the bundle locally and load only model files you trust, since Joblib bundles use pickle.

## Model and project structure

The final model averages two LightGBM predictions. One model weights lower-priced areas more heavily. The other learns log-transformed values and converts them back to dollars. Both models use housing ratios, ocean proximity, and features derived from nearby areas and their observed prices.

| Path | Purpose |
| --- | --- |
| [`model/`](model/) | Data checks, features, evaluation, training, and prediction |
| [`data/historical_test_rows.txt`](data/historical_test_rows.txt) | Zero-based test row positions in the pinned CSV, with the remaining rows used for training |
| [`web/`](web/) | Local prediction form and Python server |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |

See the [model guide](model/README.md) for input definitions and a Python example.

## Dataset and licensing

The project uses Aurélien Géron's modified California Housing dataset, based on 1990 Census data used by R. Kelley Pace and Ronald Barry in *Sparse Spatial Autoregressions*. This version contains 20,640 block groups, 207 missing bedroom counts, and an ocean proximity category. The recorded median value is capped at $500,001. The historical block-group estimates have a different purpose from current individual property appraisals. [Upstream dataset notes](https://github.com/ageron/handson-ml2/blob/aa555aa16b9d0af6c84e67c7757f3317d05acb12/datasets/housing/README.md)

The download script retrieves a pinned upstream CSV and verifies its SHA-256 checksum. Dataset redistribution terms are unconfirmed, so raw data and the generated model bundle are kept local. A license for the project code remains for the author to choose.
