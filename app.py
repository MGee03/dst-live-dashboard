import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Geomagnetic Storm Forecast (Dst)", layout="wide")

URLS = {
    "dst": "https://services.swpc.noaa.gov/products/kyoto-dst.json",
    "sw": "https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind.json",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; DstSpaceWeatherDashboard/1.0)",
    "Accept": "application/json",
}


def fetch_json(url):
  response = requests.get(url, headers=HEADERS, timeout=15)
  response.raise_for_status()
  return response.json()


@st.cache_resource
def load_models():
  with open("models/feature_cols.json") as f:
    cols = json.load(f)
  models = {}
  for h in [1, 2, 3]:
    model = xgb.XGBRegressor()
    model.load_model(f"models/xgb_dst_{h}h.json")
    models[h] = model
  return models, cols


@st.cache_data(ttl=60)
def fetch_and_prepare_data():
  raw_dst = fetch_json(URLS["dst"])
  df_dst = pd.DataFrame(raw_dst[1:], columns=raw_dst[0])
  df_dst["time_tag"] = pd.to_datetime(df_dst["time_tag"], utc=True)
  df_dst = (
      df_dst.set_index("time_tag")[["dst"]]
      .rename(columns={"dst": "Dst"})
      .tail(36)
  )
  df_dst["Dst"] = pd.to_numeric(df_dst["Dst"], errors="coerce")
  hourly_dst = df_dst.resample("1h").mean()

  raw_sw = fetch_json(URLS["sw"])
  df_sw = pd.DataFrame(raw_sw[1:], columns=raw_sw[0])
  df_sw["time_tag"] = pd.to_datetime(df_sw["time_tag"], utc=True)
  df_sw = df_sw.set_index("time_tag")[
      ["bt", "bx", "by", "bz", "speed", "density"]
  ].rename(
      columns={
          "bt": "B",
          "bx": "BX",
          "by": "BY",
          "bz": "BZ",
          "speed": "Speed",
          "density": "Density",
      }
  )
  df_sw = df_sw.apply(pd.to_numeric, errors="coerce")
  hourly_sw = df_sw.resample("1h").mean()

  df = hourly_dst.join(hourly_sw, how="inner").ffill()
  df["Pressure"] = 1.6726e-6 * df["Density"] * (df["Speed"] ** 2)
  df["E"] = -df["Speed"] * df["BZ"] * 1e-3

  df["Dst_diff1"] = df["Dst"].diff(1)
  df["Dst_diff3"] = df["Dst"].diff(3)

  for lag in range(1, 5):
    df[f"Dst_lag{lag}"] = df["Dst"].shift(lag)

  for col in ["B", "BX", "BY", "BZ", "Speed", "Density", "Pressure", "E"]:
    for lag in range(1, 4):
      df[f"{col}_lag{lag}"] = df[col].shift(lag)

  return df.dropna().tail(24)


models, feature_cols = load_models()

st.title("🛰️ Space Weather Monitor & Dst Index Forecast (XGBoost)")
st.caption(
    "Live Data: Kyoto Dst (1h) + Propagated Solar Wind L1 (NOAA SWPC) |"
    " Auto-refresh every 60s"
)


@st.fragment(run_every=60)
def live_dashboard():
  try:
    df = fetch_and_prepare_data()
  except Exception as error:
    st.warning(
        "Temporary connection issue with NOAA SWPC server (retrying in 60s)."
        f" Details: {error}"
    )
    return

  if df.empty:
    st.warning("Waiting for complete hourly data from NOAA...")
    return

  latest = df.iloc[[-1]]
  last_time = latest.index[0]
  x_live = latest.reindex(columns=feature_cols)

  predictions = {h: float(models[h].predict(x_live)[0]) for h in [1, 2, 3]}
  current_dst = float(latest["Dst"].iloc[0])
  current_bz = float(latest["BZ"].iloc[0])
  current_speed = float(latest["Speed"].iloc[0])

  col1, col2, col3, col4, col5 = st.columns(5)
  col1.metric("Current Dst (UTC)", f"{current_dst:.1f} nT")
  col2.metric(
      "Forecast +1h",
      f"{predictions[1]:.1f} nT",
      f"{predictions[1] - current_dst:+.1f} nT",
  )
  col3.metric(
      "Forecast +2h",
      f"{predictions[2]:.1f} nT",
      f"{predictions[2] - current_dst:+.1f} nT",
  )
  col4.metric(
      "Forecast +3h",
      f"{predictions[3]:.1f} nT",
      f"{predictions[3] - current_dst:+.1f} nT",
  )
  col5.metric(
      "Solar Wind L1 (BZ / V)",
      f"{current_bz:.1f} nT",
      f"{current_speed:.0f} km/s",
      delta_color="off",
  )

  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=df.index,
          y=df["Dst"],
          mode="lines+markers",
          name="Observed Kyoto Dst (1h)",
          line=dict(color="#1f77b4", width=2.5),
      )
  )

  future_times = [
      last_time,
      last_time + pd.Timedelta(hours=1),
      last_time + pd.Timedelta(hours=2),
      last_time + pd.Timedelta(hours=3),
  ]
  future_values = [current_dst, predictions[1], predictions[2], predictions[3]]

  fig.add_trace(
      go.Scatter(
          x=future_times,
          y=future_values,
          mode="lines+markers",
          name="XGBoost Forecast (+1h to +3h)",
          line=dict(color="#d62728", width=3, dash="dash"),
          marker=dict(size=9),
      )
  )

  fig.add_hline(
      y=-50,
      line_dash="dot",
      line_color="orange",
      annotation_text="Moderate Storm (-50 nT)",
  )
  fig.add_hline(
      y=-150,
      line_dash="dot",
      line_color="red",
      annotation_text="Severe Storm (-150 nT)",
  )
  fig.update_layout(
      height=450,
      yaxis_title="Dst [nT]",
      xaxis_title="Time (UTC)",
      hovermode="x unified",
  )
  st.plotly_chart(fig, use_container_width=True)

  with st.expander("Recent Hourly L1 Data Preview"):
    st.dataframe(
        df[["Dst", "BZ", "B", "Speed", "Density", "Pressure", "E"]]
        .tail(8)
        .round(2)
    )


live_dashboard()
