import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from catboost import CatBoostRegressor


st.set_page_config(page_title="Hotel KPI Forecasting", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "hospitality_portfolio_daily.csv"
MODELS_DIR = ROOT / "models"
OCC_MODEL_PATH = MODELS_DIR / "occupancy_model.cbm"
ADR_MODEL_PATH = MODELS_DIR / "adr_model.cbm"
METADATA_PATH = MODELS_DIR / "metadata.json"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["property_id", "date"]).reset_index(drop=True)

    # Match the phase-two notebook: repair revenue/ADR gaps before modeling.
    df["adr"] = df.groupby("property_id")["adr"].transform(lambda s: s.ffill().bfill())
    df["other_revenue"] = df.groupby("property_id")["other_revenue"].transform(lambda s: s.ffill().bfill())
    df["room_revenue"] = df["rooms_sold"] * df["adr"]
    df["total_revenue"] = df["room_revenue"] + df["other_revenue"]
    return df


@st.cache_resource
def load_models():
    occ_model = CatBoostRegressor()
    occ_model.load_model(str(OCC_MODEL_PATH))

    adr_model = CatBoostRegressor()
    adr_model.load_model(str(ADR_MODEL_PATH))

    metadata = json.loads(METADATA_PATH.read_text())
    return occ_model, adr_model, metadata


def validate_assets():
    missing = [
        str(path.relative_to(ROOT))
        for path in [DATA_PATH, OCC_MODEL_PATH, ADR_MODEL_PATH, METADATA_PATH]
        if not path.exists()
    ]
    if missing:
        st.error("Missing required deployment files: " + ", ".join(missing))
        st.stop()


def add_calendar(row_date):
    month = row_date.month
    dow = row_date.dayofweek
    return {
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "is_weekend": int(dow >= 5),
        "is_holiday": int((month, row_date.day) in {(1, 1), (7, 4), (12, 25), (12, 31)}),
    }


def lag_value(values, lag):
    if len(values) >= lag:
        return float(values[-lag])
    return float(values[-1])


def rolling_mean(values, window):
    if len(values) >= window:
        return float(np.mean(values[-window:]))
    return float(np.mean(values))


def category_code(value, categories):
    if value in categories:
        return categories.index(value)
    return 0


def build_occ_row(hist, row_date, property_id, property_type, event_flag, metadata):
    occ_values = hist["occupancy"].astype(float).tolist()
    row = {
        "occ_lag1": lag_value(occ_values, 1),
        "occ_lag7": lag_value(occ_values, 7),
        "occ_lag14": lag_value(occ_values, 14),
        "occ_lag365": lag_value(occ_values, 365),
        "occ_ma7": rolling_mean(occ_values, 7),
        "occ_ma28": rolling_mean(occ_values, 28),
        "event_flag": int(event_flag),
        "property_id_code": category_code(property_id, metadata["property_id_categories"]),
        "property_type_code": category_code(property_type, metadata["property_type_categories"]),
    }
    row.update(add_calendar(row_date))
    return row


def build_adr_row(hist, row_date, property_id, property_type, occ_pred, event_flag, metadata):
    adr_values = hist["adr"].astype(float).tolist()
    row = {
        "occ_pred": float(occ_pred),
        "adr_lag1": lag_value(adr_values, 1),
        "adr_lag7": lag_value(adr_values, 7),
        "adr_lag14": lag_value(adr_values, 14),
        "adr_lag365": lag_value(adr_values, 365),
        "adr_ma7": rolling_mean(adr_values, 7),
        "adr_ma28": rolling_mean(adr_values, 28),
        "event_flag": int(event_flag),
        "property_id_code": category_code(property_id, metadata["property_id_categories"]),
        "property_type_code": category_code(property_type, metadata["property_type_categories"]),
    }
    row.update(add_calendar(row_date))
    return row


def event_flags_for_horizon(horizon, scenario):
    flags = [0] * horizon
    if scenario == "One peak event week":
        start = max(0, horizon // 2 - 1)
        for idx in range(start, min(horizon, start + 4)):
            flags[idx] = 1
    elif scenario == "Recurring event days":
        for idx in range(0, horizon, 5):
            flags[idx] = 1
    elif scenario == "Full compression period":
        flags = [1] * horizon
    return flags


def forecast_property(history, occ_model, adr_model, metadata, horizon, event_flags):
    hist = history.sort_values("date").copy()
    first = hist.iloc[0]
    property_id = first["property_id"]
    property_type = first["property_type"]
    property_name = first["property_name"]
    market = first["market"]
    rooms_available = float(hist["rooms_available"].replace(0, np.nan).ffill().iloc[-1])
    other_rev_per_room = float((hist["other_revenue"] / hist["rooms_sold"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna().tail(90).mean())
    if not np.isfinite(other_rev_per_room):
        other_rev_per_room = 0.0

    rows = []
    last_date = hist["date"].max()
    for step in range(horizon):
        row_date = last_date + timedelta(days=step + 1)
        event_flag = event_flags[step]

        occ_row = build_occ_row(hist, row_date, property_id, property_type, event_flag, metadata)
        occ_x = pd.DataFrame([{col: occ_row[col] for col in metadata["occ_features"]}])
        occ_pred = float(occ_model.predict(occ_x)[0])
        occ_pred = float(np.clip(occ_pred, 0.0, 0.995))

        adr_row = build_adr_row(hist, row_date, property_id, property_type, occ_pred, event_flag, metadata)
        adr_x = pd.DataFrame([{col: adr_row[col] for col in metadata["adr_features"]}])
        adr_pred = float(adr_model.predict(adr_x)[0])
        adr_pred = max(adr_pred, 0.0)

        rooms_sold = rooms_available * occ_pred
        room_revenue = rooms_sold * adr_pred
        total_revenue = room_revenue + rooms_sold * other_rev_per_room

        rows.append({
            "date": row_date,
            "property_id": property_id,
            "property_name": property_name,
            "market": market,
            "property_type": property_type,
            "rooms_available": rooms_available,
            "occupancy_forecast": occ_pred,
            "adr_forecast": adr_pred,
            "rooms_sold_forecast": rooms_sold,
            "room_revenue_forecast": room_revenue,
            "total_revenue_estimate": total_revenue,
            "event_flag": event_flag,
        })

        hist = pd.concat([
            hist,
            pd.DataFrame([{
                "date": row_date,
                "property_id": property_id,
                "property_name": property_name,
                "market": market,
                "property_type": property_type,
                "rooms_available": rooms_available,
                "rooms_sold": rooms_sold,
                "occupancy": occ_pred,
                "adr": adr_pred,
                "room_revenue": room_revenue,
                "other_revenue": rooms_sold * other_rev_per_room,
                "total_revenue": total_revenue,
                "is_weekend": add_calendar(row_date)["is_weekend"],
                "is_holiday": add_calendar(row_date)["is_holiday"],
                "event_flag": event_flag,
            }])
        ], ignore_index=True)

    return pd.DataFrame(rows)


def aggregate_portfolio(forecast):
    grouped = forecast.groupby("date", as_index=False).agg(
        rooms_available=("rooms_available", "sum"),
        rooms_sold_forecast=("rooms_sold_forecast", "sum"),
        room_revenue_forecast=("room_revenue_forecast", "sum"),
        total_revenue_estimate=("total_revenue_estimate", "sum"),
        event_flag=("event_flag", "max"),
    )
    grouped["occupancy_forecast"] = grouped["rooms_sold_forecast"] / grouped["rooms_available"]
    grouped["adr_forecast"] = grouped["room_revenue_forecast"] / grouped["rooms_sold_forecast"].replace(0, np.nan)
    return grouped


validate_assets()
df = load_data()
occ_model, adr_model, metadata = load_models()

st.title("Hotel KPI Forecasting")
st.caption("CatBoost occupancy and ADR forecasting for a virtual hospitality portfolio.")

with st.sidebar:
    st.header("Forecast Controls")
    horizon = st.slider("Forecast horizon", min_value=7, max_value=90, value=30, step=7)
    property_options = ["Portfolio"] + [f"{r.property_id} - {r.property_name}" for r in df[["property_id", "property_name"]].drop_duplicates().itertuples()]
    selected_property = st.selectbox("Forecast view", property_options)
    event_scenario = st.selectbox(
        "Demand event scenario",
        ["Normal demand", "One peak event week", "Recurring event days", "Full compression period"],
    )
    st.divider()
    show_history = st.checkbox("Show historical comparison", value=True)
    show_raw = st.checkbox("Show forecast table", value=False)

event_flags = event_flags_for_horizon(horizon, event_scenario)

with st.spinner("Generating forecasts..."):
    forecasts = []
    for _, property_df in df.groupby("property_id"):
        forecasts.append(forecast_property(property_df, occ_model, adr_model, metadata, horizon, event_flags))
    forecast_df = pd.concat(forecasts, ignore_index=True)

if selected_property == "Portfolio":
    view = aggregate_portfolio(forecast_df)
    title_label = "Portfolio"
    latest_hist = df.groupby("date", as_index=False).agg(
        rooms_available=("rooms_available", "sum"),
        rooms_sold=("rooms_sold", "sum"),
        room_revenue=("room_revenue", "sum"),
        total_revenue=("total_revenue", "sum"),
    )
    latest_hist["occupancy"] = latest_hist["rooms_sold"] / latest_hist["rooms_available"]
    latest_hist["adr"] = latest_hist["room_revenue"] / latest_hist["rooms_sold"].replace(0, np.nan)
else:
    selected_id = selected_property.split(" - ", 1)[0]
    view = forecast_df[forecast_df["property_id"] == selected_id].copy()
    title_label = selected_property
    latest_hist = df[df["property_id"] == selected_id].copy()

last_hist = latest_hist.sort_values("date").iloc[-1]
first_fc = view.sort_values("date").iloc[0]
avg_fc = view.mean(numeric_only=True)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Last Actual Occupancy", f"{last_hist['occupancy']:.1%}")
kpi2.metric("Forecast Avg Occupancy", f"{avg_fc['occupancy_forecast']:.1%}")
kpi3.metric("Last Actual ADR", f"${last_hist['adr']:,.2f}")
kpi4.metric("Forecast Avg ADR", f"${avg_fc['adr_forecast']:,.2f}")

st.subheader(title_label)

tab_occ, tab_adr, tab_revenue = st.tabs(["Occupancy", "ADR", "Revenue Estimate"])

with tab_occ:
    plot_df = view[["date", "occupancy_forecast"]].rename(columns={"occupancy_forecast": "Forecast"})
    fig = px.line(plot_df, x="date", y="Forecast", markers=True, title="Occupancy Forecast")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab_adr:
    plot_df = view[["date", "adr_forecast"]].rename(columns={"adr_forecast": "Forecast"})
    fig = px.line(plot_df, x="date", y="Forecast", markers=True, title="ADR Forecast")
    fig.update_yaxes(tickprefix="$")
    st.plotly_chart(fig, use_container_width=True)

with tab_revenue:
    plot_df = view[["date", "total_revenue_estimate"]].rename(columns={"total_revenue_estimate": "Forecast"})
    fig = px.line(plot_df, x="date", y="Forecast", markers=True, title="Estimated Total Revenue")
    fig.update_yaxes(tickprefix="$")
    st.plotly_chart(fig, use_container_width=True)

if show_history:
    st.subheader("Recent Historical Trend")
    hist_tail = latest_hist.sort_values("date").tail(180)
    hist_plot = hist_tail[["date", "occupancy", "adr"]].copy()
    hist_plot["occupancy_pct"] = hist_plot["occupancy"] * 100
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(hist_plot, x="date", y="occupancy_pct", title="Historical Occupancy")
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(hist_plot, x="date", y="adr", title="Historical ADR")
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(fig, use_container_width=True)

if show_raw:
    st.subheader("Forecast Table")
    st.dataframe(view, use_container_width=True)

download_df = view.copy()
download_df["occupancy_forecast"] = download_df["occupancy_forecast"].round(4)
download_df["adr_forecast"] = download_df["adr_forecast"].round(2)
download_df["total_revenue_estimate"] = download_df["total_revenue_estimate"].round(2)

st.download_button(
    "Download forecast CSV",
    data=download_df.to_csv(index=False),
    file_name="hotel_kpi_forecast.csv",
    mime="text/csv",
)

with st.expander("Model Details"):
    st.write("Occupancy model:", "`models/occupancy_model.cbm`")
    st.write("ADR model:", "`models/adr_model.cbm`")
    st.write("Test MAPE:", f"Occupancy {metadata['occ_test_mape']}%, ADR {metadata['adr_test_mape']}%")
    st.write("Latest historical date:", df["date"].max().date().isoformat())
