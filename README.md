# Hotel KPI Forecasting

This project analyzes and forecasts hotel KPIs for a virtual hospitality company. The dataset represents a fictional hotel portfolio with daily operating KPIs across multiple properties, markets, and property types.

The current modeling work has two phases:

- Phase 1: baseline occupancy forecasting with LightGBM
- Phase 2: improved occupancy and ADR forecasting with CatBoost

## Project Status

This repository currently contains:

- A synthetic hospitality portfolio dataset: `hospitality_portfolio_daily.csv`
- Phase 1 training notebook: `notebooks/training 1.ipynb`
- Phase 2 training notebook: `notebooks/training 2.ipynb`
- Baseline LightGBM occupancy model: `models/occupancy_lgbm_model.joblib`
- CatBoost occupancy model: `models/occupancy_model.cbm`
- CatBoost ADR model: `models/adr_model.cbm`
- Model feature and category metadata: `models/metadata.json`
- A legacy Streamlit dashboard: `app.py`

Note: `app.py` is from an earlier multi-KPI Random Forest version of the project and still expects old model files such as `rf_occupancy.joblib`, `rf_adr.joblib`, and `rf_revenue.joblib`. The latest committed models are CatBoost `.cbm` files, so the dashboard needs refactoring before it matches the current modeling work.

## Dataset

`hospitality_portfolio_daily.csv` is a virtual company dataset, not real hotel operating data.

Dataset profile:

- Rows: 15,342
- Date range: 2019-01-01 to 2025-12-31
- Properties: 6
- Markets: 4 fictional markets
- Property types: business, resort, extended stay
- Current modeled targets: `occupancy`, `adr`

Main columns:

- `date`
- `property_id`
- `property_name`
- `market`
- `property_type`
- `rooms_available`
- `rooms_sold`
- `adr`
- `room_revenue`
- `other_revenue`
- `total_revenue`
- `cancel_rate`
- `lead_time_days`
- `share_direct`
- `share_ota`
- `share_corporate`
- `share_group`
- `is_weekend`
- `is_holiday`
- `event_flag`
- `occupancy`

The data includes simulated demand shocks and recovery patterns. Portfolio-wide average occupancy in the notebook shows a sharp 2020 decline followed by recovery through 2025.

## Modeling Approach

### Phase 1: LightGBM Occupancy Baseline

`notebooks/training 1.ipynb` trains a LightGBM regression model to forecast daily property-level occupancy.

- `occupancy`

Feature groups:

- Occupancy lag features: `occ_lag1`, `occ_lag7`, `occ_lag14`, `occ_lag365`
- Rolling occupancy features: `occ_ma7`, `occ_ma28`
- Calendar seasonality: sine/cosine month and day-of-week encodings
- Demand flags: `is_weekend`, `is_holiday`, `event_flag`
- Property identifiers: encoded `property_id` and `property_type`

The rolling averages are shifted before rolling, which avoids using the current day's target value as an input feature.

### Phase 2: CatBoost Occupancy and ADR Models

`notebooks/training 2.ipynb` extends the modeling work with CatBoost models for both occupancy and ADR.

Occupancy target:

- `occupancy`

Occupancy feature groups:

- Occupancy lag features: `occ_lag1`, `occ_lag7`, `occ_lag14`, `occ_lag365`
- Rolling occupancy features: `occ_ma7`, `occ_ma28`
- Calendar seasonality: `month_sin`, `month_cos`, `dow_sin`, `dow_cos`
- Demand flags: `is_weekend`, `is_holiday`, `event_flag`
- Property identifiers: `property_id_code`, `property_type_code`

ADR target:

- `adr`

ADR feature groups:

- Predicted occupancy: `occ_pred`
- ADR lag features: `adr_lag1`, `adr_lag7`, `adr_lag14`, `adr_lag365`
- Rolling ADR features: `adr_ma7`, `adr_ma28`
- Calendar seasonality and demand flags
- Property identifiers

The ADR model is a second-stage model: it uses the occupancy model's predicted occupancy as an input, then combines it with ADR history and calendar/property features.

## Validation

Both training notebooks use a time-based split:

- Train: through 2023-12-31
- Validation: 2024-01-01 to 2024-12-31
- Test: 2025-01-01 to 2025-12-31

Phase 1 reported results:

| Split | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Occupancy validation | 0.0236 | 0.0312 | 2.99% |
| Occupancy test | 0.0234 | 0.0310 | 2.90% |

Most important features in the trained model are recent and seasonal occupancy signals, especially `occ_lag7`, `occ_lag1`, `occ_lag14`, `occ_ma7`, `occ_lag365`, and `occ_ma28`.

Phase 2 reported test results:

| Model | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Occupancy CatBoost | 0.0202 | 0.0265 | 2.51% |
| ADR CatBoost | 3.4344 | 4.3833 | 1.92% |

Phase 2 improves the occupancy test MAPE from 2.90% to 2.51% and adds an ADR forecasting model with 1.92% test MAPE.

## Project Structure

```text
hotel_kpi_forecasting/
├── app.py                              # Legacy Streamlit dashboard from prior model version
├── hospitality_portfolio_daily.csv     # Virtual hospitality company daily KPI dataset
├── models/
│   ├── occupancy_lgbm_model.joblib     # Phase 1 LightGBM occupancy model
│   ├── occupancy_model.cbm             # Phase 2 CatBoost occupancy model
│   ├── adr_model.cbm                   # Phase 2 CatBoost ADR model
│   └── metadata.json                   # Feature lists, categorical indexes, params, metrics
├── notebooks/
│   ├── training 1.ipynb                # EDA, feature engineering, training, validation
│   ├── training 2.ipynb                # CatBoost occupancy + ADR training
│   └── models/
│       └── README.md
├── requirements.txt
├── .streamlit/
│   └── secrets.toml.example
└── README.md
```

## Setup

```bash
git clone https://github.com/Ameytillu/hotel_kpi_forecasting.git
cd hotel_kpi_forecasting
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The training notebooks also use LightGBM, CatBoost, and Matplotlib. If they are not already installed:

```bash
pip install lightgbm catboost matplotlib
```

## How to Reproduce the Models

Phase 1 baseline:

1. Open `notebooks/training 1.ipynb`.
2. Run the notebook from top to bottom.
3. The notebook reads `hospitality_portfolio_daily.csv`.
4. It creates lag, rolling, calendar, and categorical features.
5. It trains an `LGBMRegressor`.
6. It saves the model to `models/occupancy_lgbm_model.joblib`.

Phase 2 CatBoost models:

1. Open `notebooks/training 2.ipynb`.
2. Run the notebook from top to bottom.
3. The notebook fills missing revenue/ADR fields, builds occupancy and ADR lag features, and applies the same time-based train/validation/test split.
4. It tunes CatBoost hyperparameters with sampled parameter search.
5. It trains the final occupancy model on train+validation data.
6. It creates `occ_pred` and trains the ADR model.
7. It saves `models/occupancy_model.cbm`, `models/adr_model.cbm`, and `models/metadata.json`.

## Current Limitations

- The company and dataset are virtual, so results demonstrate modeling workflow rather than real business performance.
- The current model suite forecasts occupancy and ADR. Revenue forecasting is not included yet.
- The Streamlit app is not yet aligned with the current CatBoost model files.
- The notebooks use absolute local file paths in some cells; these should be changed to relative paths for portability.
- Phase 2 fills missing ADR and revenue fields before feature generation. This is acceptable for the virtual dataset workflow, but a real company dataset would need a documented missing-data policy.
- `catboost_info/` is generated during CatBoost training and is intentionally ignored by Git.

## Recommended Next Steps

- Refactor `app.py` to load `models/occupancy_model.cbm`, `models/adr_model.cbm`, and `models/metadata.json`.
- Add a reusable training script in addition to the notebook.
- Add `lightgbm`, `catboost`, and `matplotlib` to `requirements.txt` if the notebooks are part of the supported workflow.
- Add a revenue model only after defining leakage-safe revenue features.
- Add inference utilities that rebuild the same lag, rolling, calendar, and categorical features used during training.

## Author

Amey Tillu
