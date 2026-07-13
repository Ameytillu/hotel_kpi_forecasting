# Hotel KPI Forecasting

This project analyzes and forecasts occupancy for a virtual hospitality company. The dataset represents a fictional hotel portfolio with daily operating KPIs across multiple properties, markets, and property types.

The current modeling work focuses on occupancy forecasting using historical occupancy patterns, calendar signals, event/holiday flags, and property-level categorical features.

## Project Status

This repository currently contains:

- A synthetic hospitality portfolio dataset: `hospitality_portfolio_daily.csv`
- A training and analysis notebook: `notebooks/training 1.ipynb`
- A trained occupancy model artifact: `models/occupancy_lgbm_model.joblib`
- A legacy Streamlit dashboard: `app.py`

Note: `app.py` is from an earlier multi-KPI Random Forest version of the project and still expects old model files such as `rf_occupancy.joblib`, `rf_adr.joblib`, and `rf_revenue.joblib`. The current committed model is `occupancy_lgbm_model.joblib`, so the dashboard needs refactoring before it matches the latest model.

## Dataset

`hospitality_portfolio_daily.csv` is a virtual company dataset, not real hotel operating data.

Dataset profile:

- Rows: 15,342
- Date range: 2019-01-01 to 2025-12-31
- Properties: 6
- Markets: 4 fictional markets
- Property types: business, resort, extended stay
- Target used in current model: `occupancy`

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

The notebook trains a LightGBM regression model to forecast daily property-level occupancy.

Target:

- `occupancy`

Feature groups:

- Occupancy lag features: `occ_lag1`, `occ_lag7`, `occ_lag14`, `occ_lag365`
- Rolling occupancy features: `occ_ma7`, `occ_ma28`
- Calendar seasonality: sine/cosine month and day-of-week encodings
- Demand flags: `is_weekend`, `is_holiday`, `event_flag`
- Property identifiers: encoded `property_id` and `property_type`

The rolling averages are shifted before rolling, which avoids using the current day's target value as an input feature.

## Validation

The notebook uses a time-based split:

- Train: through 2023-12-31
- Validation: 2024-01-01 to 2024-12-31
- Test: 2025-01-01 to 2025-12-31

Reported notebook results:

| Split | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Validation | 0.0236 | 0.0312 | 2.99% |
| Test | 0.0234 | 0.0310 | 2.90% |

Most important features in the trained model are recent and seasonal occupancy signals, especially `occ_lag7`, `occ_lag1`, `occ_lag14`, `occ_ma7`, `occ_lag365`, and `occ_ma28`.

## Project Structure

```text
hotel_kpi_forecasting/
├── app.py                              # Legacy Streamlit dashboard from prior model version
├── hospitality_portfolio_daily.csv     # Virtual hospitality company daily KPI dataset
├── models/
│   └── occupancy_lgbm_model.joblib     # Current trained occupancy model
├── notebooks/
│   ├── training 1.ipynb                # EDA, feature engineering, training, validation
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

The training notebook also uses LightGBM and Matplotlib. If they are not already installed:

```bash
pip install lightgbm matplotlib
```

## How to Reproduce the Model

1. Open `notebooks/training 1.ipynb`.
2. Run the notebook from top to bottom.
3. The notebook reads `hospitality_portfolio_daily.csv`.
4. It creates lag, rolling, calendar, and categorical features.
5. It trains an `LGBMRegressor`.
6. It saves the model to `models/occupancy_lgbm_model.joblib`.

## Current Limitations

- The company and dataset are virtual, so results demonstrate modeling workflow rather than real business performance.
- The current model forecasts occupancy only. ADR and revenue forecasting are not included in the latest committed model.
- The Streamlit app is not yet aligned with the new LightGBM occupancy model.
- The notebook uses an absolute local file path in one cell; this should be changed to a relative path for portability.
- Revenue columns contain some missing values, although the current occupancy model does not use revenue as a feature.

## Recommended Next Steps

- Refactor `app.py` to load `models/occupancy_lgbm_model.joblib`.
- Add a reusable training script in addition to the notebook.
- Store feature names and preprocessing metadata with the model.
- Add `lightgbm` and `matplotlib` to `requirements.txt` if the notebook is part of the supported workflow.
- Extend the model suite to ADR and revenue only after defining leakage-safe features for each target.

## Author

Amey Tillu
