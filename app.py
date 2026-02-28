import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import requests
import plotly.express as px
from datetime import datetime, timedelta
import json

# =========================================================
# 1) Page config
# =========================================================
st.set_page_config(page_title="Hotel KPI Forecasting Dashboard", layout="wide")

# Always resolve paths relative to THIS file location
ROOT = Path(__file__).resolve().parent

# Default data file expected in same folder as app.py
DEFAULT_DATA = ROOT / "portfolio_features_ready.csv"

# Try models in these locations (auto-detect)
MODEL_DIR_CANDIDATES = [
    ROOT / "models",
    ROOT / "notebooks" / "models",
]

def find_models_dir():
    for d in MODEL_DIR_CANDIDATES:
        if (d / "rf_occupancy.joblib").exists() and (d / "features_rf_occupancy.joblib").exists():
            return d
    return None

MODELS_DIR = find_models_dir()

# =========================================================
# 2) Market config (hide lat/lon from user)
# =========================================================
MARKETS = {
    "Dallas, TX": {"lat": 32.7767, "lon": -96.7970, "tz": "America/Chicago"},
    "New York, NY": {"lat": 40.7128, "lon": -74.0060, "tz": "America/New_York"},
    "Miami, FL": {"lat": 25.7617, "lon": -80.1918, "tz": "America/New_York"},
    "Los Angeles, CA": {"lat": 34.0522, "lon": -118.2437, "tz": "America/Los_Angeles"},
}

# =========================================================
# 3) Weather (Open-Meteo, no key)
# =========================================================
@st.cache_data(ttl=60 * 60)
def fetch_weather_forecast_openmeteo(lat, lon, days=14, tz="America/Chicago"):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max",
        "forecast_days": int(days),
        "timezone": tz
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    out = pd.DataFrame({
        "date": pd.to_datetime(data["daily"]["time"]),
        "temp_max": data["daily"]["temperature_2m_max"],
        "temp_min": data["daily"]["temperature_2m_min"],
        "precip_mm": data["daily"]["precipitation_sum"],
        "wind_kph": data["daily"]["windspeed_10m_max"],
    })
    out["temp_avg"] = (out["temp_max"] + out["temp_min"]) / 2.0
    return out[["date", "temp_avg", "precip_mm", "wind_kph"]]

# =========================================================
# 3b) Events API (Ticketmaster - Free tier, demo fallback)
# =========================================================
TICKETMASTER_API_KEY = st.secrets.get("TICKETMASTER_API_KEY", None)

CITY_MAPPINGS = {
    "Dallas, TX": "Dallas",
    "New York, NY": "Manhattan",
    "Miami, FL": "Miami",
    "Los Angeles, CA": "Los Angeles",
}

def get_demo_events(city, market_name, days=14):
    """Generate demo events for testing without API key"""
    today = datetime.now().date()
    events = []
    event_types = [f"{city} Concert", f"{city} Convention", f"{city} Sports Event", f"{city} Festival"]
    
    for i in range(days):
        if i % 3 == 0:  # Events every 3 days for demo
            event_date = today + timedelta(days=i)
            events.append({
                "date": event_date.strftime("%Y-%m-%d"),
                "name": f"{event_types[i % len(event_types)]} #{i//3 + 1}",
                "source": "Demo",
                "impact": "high" if i % 5 == 0 else "medium",
            })
    return events

@st.cache_data(ttl=60 * 60)
def fetch_events_ticketmaster(city_name, days=14):
    """Fetch events from Ticketmaster Discovery API (free tier)"""
    if not TICKETMASTER_API_KEY:
        return get_demo_events(city_name, city_name, days)
    
    try:
        url = "https://app.ticketmaster.com/discovery/v2/events.json"
        today = datetime.now().date()
        start_date = today.strftime("%Y-%m-%dT00:00:00Z")
        end_date = (today + timedelta(days=days)).strftime("%Y-%m-%dT23:59:59Z")
        
        params = {
            "apikey": TICKETMASTER_API_KEY,
            "city": city_name,
            "startDateTime": start_date,
            "endDateTime": end_date,
            "size": 20,
            "sort": "date,asc"
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        events = []
        if "_embedded" in data and "events" in data["_embedded"]:
            for event in data["_embedded"]["events"]:
                events.append({
                    "date": event["dates"]["start"]["localDate"],
                    "name": event.get("name", "Unknown"),
                    "source": "Ticketmaster",
                    "impact": "high" if event["classifications"][0].get("primary", False) else "medium",
                })
        return events
    except Exception as e:
        st.warning(f"Could not fetch real events for {city_name}. Using demo events. Error: {str(e)}")
        return get_demo_events(city_name, city_name, days)

# =========================================================
# 4) Feature helpers
# =========================================================
def add_calendar_features(df):
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df

def ensure_numeric(df):
    out = df.copy()
    for c in out.columns:
        if c != "date":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.ffill().bfill().fillna(0)

def safe_load_portfolio_df(uploaded_file=None):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DEFAULT_DATA)

    if "date" not in df.columns:
        st.error("Your file must contain a `date` column.")
        st.stop()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df

def load_model_bundle(model_name: str):
    """
    model_name: rf_occupancy / rf_adr / rf_revenue
    expects:
      - MODELS_DIR/model_name.joblib
      - MODELS_DIR/features_model_name.joblib
    """
    model_path = MODELS_DIR / f"{model_name}.joblib"
    feats_path = MODELS_DIR / f"features_{model_name}.joblib"
    if not model_path.exists() or not feats_path.exists():
        return None, None
    return joblib.load(model_path), joblib.load(feats_path)

# =========================================================
# 5) Recursive forecast for lag/rolling features
# =========================================================
def recursive_forecast(history_df, future_weather_df, target_name, model, feature_cols, horizon_days, event_future=None):
    hist = history_df.copy().sort_values("date").reset_index(drop=True)
    fut = future_weather_df.copy().sort_values("date").reset_index(drop=True)
    fut = fut.iloc[:horizon_days].copy()

    # Event future vector
    if event_future is None:
        fut["event_flag"] = 0
    else:
        fut["event_flag"] = np.array(event_future[:len(fut)], dtype=int)

    fut = add_calendar_features(fut)

    preds = []

    for i in range(len(fut)):
        row_date = fut.loc[i, "date"]

        # Known future inputs
        row = {
            "date": row_date,
            "temp_avg": fut.loc[i, "temp_avg"],
            "precip_mm": fut.loc[i, "precip_mm"],
            "wind_kph": fut.loc[i, "wind_kph"],
            "event_flag": fut.loc[i, "event_flag"],
            "is_weekend": fut.loc[i, "is_weekend"],
            "day_of_week": fut.loc[i, "day_of_week"],
            "month": fut.loc[i, "month"],
            "year": fut.loc[i, "year"],
            "day_of_year": fut.loc[i, "day_of_year"],
        }

        # Carry forward last known operational columns if they exist
        for col in ["cancel_rate","lead_time_days","share_direct","share_corporate","share_ota","share_group"]:
            if col in hist.columns:
                row[col] = float(hist[col].iloc[-1])

        # Target-specific lag/rolling naming
        if target_name == "total_revenue":
            base = "total_revenue"; lag7, lag14, ma7 = "rev_lag7","rev_lag14","rev_ma7"
        elif target_name == "occupancy":
            base = "occupancy"; lag7, lag14, ma7 = "occ_lag7","occ_lag14","occ_ma7"
        elif target_name == "adr":
            base = "adr"; lag7, lag14, ma7 = "adr_lag7","adr_lag14","adr_ma7"
        else:
            raise ValueError("Unknown target")

        # Compute lag/rolling values from history (includes prior predictions)
        if base in hist.columns:
            if lag7 in feature_cols:
                row[lag7] = float(hist[base].iloc[-7]) if len(hist) >= 7 else float(hist[base].iloc[-1])
            if lag14 in feature_cols:
                row[lag14] = float(hist[base].iloc[-14]) if len(hist) >= 14 else float(hist[base].iloc[-1])
            if ma7 in feature_cols:
                row[ma7] = float(hist[base].iloc[-7:].mean()) if len(hist) >= 7 else float(hist[base].mean())

        # Build X row exactly matching feature_cols
        X_row = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
        X_row = ensure_numeric(X_row)

        yhat = float(model.predict(X_row)[0])
        preds.append(yhat)

        # Append prediction into history for recursion
        hist = pd.concat([hist, pd.DataFrame([{"date": row_date, base: yhat}])], ignore_index=True)

    out = fut[["date","temp_avg","precip_mm","wind_kph","event_flag"]].copy()
    out["forecast"] = preds
    return out

# =========================================================
# 6) Header
# =========================================================
st.title("🏨 Hotel KPI Forecasting Dashboard")
st.caption("Portfolio-level forecasting for Occupancy, ADR, and Revenue using saved ML models + live weather.")

# =========================================================
# 7) Sidebar (simple controls)
# =========================================================
with st.sidebar:
    st.header("Controls")

    market = st.selectbox("Market", list(MARKETS.keys()), index=0)
    horizon = st.slider("Forecast horizon (days)", 7, 30, 14)

    st.divider()
    st.subheader("Data source")

    use_upload = st.toggle("Upload a data file instead", value=False)
    uploaded = None
    if use_upload:
        uploaded = st.file_uploader("Upload portfolio_features_ready.csv", type=["csv"])

    show_weather_table = st.checkbox("Show weather inputs table", value=False)

    # Events API setup section
    st.divider()
    with st.expander("🎫 Events API Setup"):
        st.write("**Get real events (optional upgrade)**")
        st.write("""
        1. Go to: https://developer.ticketmaster.com
        2. Sign up (free) and create an app
        3. Copy your API key
        4. Create `.streamlit/secrets.toml` in project folder
        5. Add: `TICKETMASTER_API_KEY = "your-key-here"`
        6. Reload the app!
        
        For now, demo events are showing. Get a real API key to see actual city events.
        """)

    # Debug (optional)
    with st.expander("Debug paths"):
        st.write("App folder:", str(ROOT))
        st.write("Default data:", str(DEFAULT_DATA))
        st.write("Default data exists?", DEFAULT_DATA.exists())
        st.write("Models dir:", str(MODELS_DIR) if MODELS_DIR else "Not found")
        st.write("Ticketmaster API key set?", "✓ Yes" if TICKETMASTER_API_KEY else "✗ No (using demo events)")

# =========================================================
# 8) Validate models exist
# =========================================================
if MODELS_DIR is None:
    st.error(
        "I couldn't find your saved models.\n\n"
        "Expected files in either `models/` or `notebooks/models/`:\n"
        "- rf_occupancy.joblib + features_rf_occupancy.joblib\n"
        "- rf_adr.joblib + features_rf_adr.joblib\n"
        "- rf_revenue.joblib + features_rf_revenue.joblib\n"
    )
    st.stop()

# =========================================================
# 9) Load data (friendly error handling)
# =========================================================
if use_upload:
    if uploaded is None:
        st.warning("Please upload your `portfolio_features_ready.csv` to continue.")
        st.stop()
    hist_df = safe_load_portfolio_df(uploaded)
else:
    if not DEFAULT_DATA.exists():
        st.error(
            "I couldn't find `portfolio_features_ready.csv` in your project folder.\n\n"
            "Fix:\n"
            "1) Put `portfolio_features_ready.csv` in the SAME folder as `app.py`\n"
            "2) OR toggle **Upload a data file instead** and upload it"
        )
        st.stop()
    hist_df = safe_load_portfolio_df()

# =========================================================
# 10) Load models
# =========================================================
occ_model, occ_feats = load_model_bundle("rf_occupancy")
adr_model, adr_feats = load_model_bundle("rf_adr")
rev_model, rev_feats = load_model_bundle("rf_revenue")

if any(x is None for x in [occ_model, adr_model, rev_model, occ_feats, adr_feats, rev_feats]):
    st.error(
        "Some model files are missing in your models folder.\n\n"
        "Expected:\n"
        "- rf_occupancy.joblib + features_rf_occupancy.joblib\n"
        "- rf_adr.joblib + features_rf_adr.joblib\n"
        "- rf_revenue.joblib + features_rf_revenue.joblib\n"
    )
    st.stop()

# =========================================================
# 11) Weather forecast (behind the scenes)
# =========================================================
m = MARKETS[market]
with st.spinner("Fetching weather forecast..."):
    w_fore = fetch_weather_forecast_openmeteo(m["lat"], m["lon"], days=horizon, tz=m["tz"])

if show_weather_table:
    st.subheader("Weather inputs (daily forecast)")
    st.dataframe(w_fore, use_container_width=True)

# =========================================================
# 12) Demand scenario controls (real-world feel)
# =========================================================
st.subheader("Scenario controls")

col1, col2, col3 = st.columns([1,1,2])

with col1:
    event_scenario = st.selectbox(
        "Citywide demand events",
        ["None", "One peak event week", "Multiple event days", "Use upcoming events"],
        index=0
    )

with col2:
    pricing_posture = st.selectbox(
        "Pricing posture",
        ["Neutral", "Aggressive (push ADR)", "Defensive (protect Occ)"],
        index=0
    )

with col3:
    st.caption("Real citywide events can drive occupancy & ADR. Select 'Use upcoming events' to see them below!")

# =========================================================
# 12b) Fetch and display real events
# =========================================================
city_name = CITY_MAPPINGS.get(market, market.split(",")[0])
with st.expander("📅 Upcoming events in " + city_name, expanded=event_scenario == "Use upcoming events"):
    try:
        events_df = pd.DataFrame(fetch_events_ticketmaster(city_name, days=horizon))
        if not events_df.empty:
            st.dataframe(events_df, use_container_width=True)
            st.caption(f"💡 Tip: Events drive occupancy. The model considers event_flag in forecasts.")
        else:
            st.info("No events found for this period.")
    except Exception as e:
        st.warning(f"Could not fetch events: {str(e)}")

# Map scenario to event_future array
event_future = [0] * len(w_fore)
if event_scenario == "One peak event week":
    mid = len(event_future) // 2
    for j in range(3):
        idx = min(len(event_future) - 1, mid + j)
        event_future[idx] = 1
elif event_scenario == "Multiple event days":
    for i in range(0, len(event_future), 4):
        event_future[i] = 1
elif event_scenario == "Use upcoming events":
    # Map real events to forecast dates
    try:
        events_list = fetch_events_ticketmaster(city_name, days=horizon)
        for event in events_list:
            event_date = pd.to_datetime(event["date"]).date()
            for idx, row in w_fore.iterrows():
                if row["date"].date() == event_date:
                    event_future[idx] = 1
                    break
    except:
        pass

# =========================================================
# 13) Generate forecasts
# =========================================================
with st.spinner("Generating forecasts from saved ML models..."):
    occ_fc = recursive_forecast(hist_df, w_fore, "occupancy", occ_model, occ_feats, horizon, event_future=event_future)
    adr_fc = recursive_forecast(hist_df, w_fore, "adr", adr_model, adr_feats, horizon, event_future=event_future)
    rev_fc = recursive_forecast(hist_df, w_fore, "total_revenue", rev_model, rev_feats, horizon, event_future=event_future)

# =========================================================
# 14) Snapshot KPIs
# =========================================================
st.subheader("Current snapshot")

c1, c2, c3, c4 = st.columns(4)

last_occ = float(hist_df["occupancy"].iloc[-1]) if "occupancy" in hist_df.columns else np.nan
last_adr = float(hist_df["adr"].iloc[-1]) if "adr" in hist_df.columns else np.nan
last_rev = float(hist_df["total_revenue"].iloc[-1]) if "total_revenue" in hist_df.columns else np.nan

c1.metric("Market", market)
c2.metric("Last Occupancy", f"{last_occ*100:.1f}%" if np.isfinite(last_occ) else "N/A")
c3.metric("Last ADR", f"{last_adr:,.2f}" if np.isfinite(last_adr) else "N/A")
c4.metric("Last Revenue", f"{last_rev/1_000_000:,.2f}M" if np.isfinite(last_rev) else "N/A")

# =========================================================
# 15) Forecast charts (tabs)
# =========================================================
st.subheader("Forecast results")

tab1, tab2, tab3 = st.tabs(["Occupancy", "ADR", "Revenue"])

with tab1:
    fig = px.line(occ_fc, x="date", y="forecast", title="Occupancy forecast")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.line(adr_fc, x="date", y="forecast", title="ADR forecast")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    # show revenue in Millions for readability
    rev_plot = rev_fc.copy()
    rev_plot["forecast_m"] = rev_plot["forecast"] / 1_000_000
    fig = px.line(rev_plot, x="date", y="forecast_m", title="Total Revenue forecast (Millions)")
    st.plotly_chart(fig, use_container_width=True)

# =========================================================
# 16) Download forecasts
# =========================================================
st.subheader("Download forecasts")

all_fc = (
    occ_fc.rename(columns={"forecast": "occupancy_forecast"})
    .merge(adr_fc[["date","forecast"]].rename(columns={"forecast":"adr_forecast"}), on="date")
    .merge(rev_fc[["date","forecast"]].rename(columns={"forecast":"revenue_forecast"}), on="date")
)

st.download_button(
    "Download forecast CSV",
    data=all_fc.to_csv(index=False),
    file_name="kpi_forecasts_weather_driven.csv",
    mime="text/csv"
)

st.caption("✓ Events API integrated! 📅 Add your Ticketmaster API key in sidebar > Events API Setup for real-time city events.")