# 🛰️ Real-Time Geomagnetic Storm Forecasting (Dst Index)

> **⚠️ Academic & Anti-Plagiarism Notice**  
> This project—including the predictive machine learning models, feature engineering pipeline, and real-time monitoring dashboard—was developed as part of an **Engineering Thesis** (*B.Eng. / Inżynier*).  
> To comply with university regulations and the mandatory **anti-plagiarism verification process**, the full training codebase, raw datasets, and pre-trained model weights remain private and will be made publicly available in this repository **after the thesis defense and verification are completed**.

# Real-Time Geomagnetic Storm Forecasting (Dst Index)

**Live Application:** [Open Interactive Dashboard (Streamlit Cloud)](https://mgee03-dst-live-dashboard-app-doalsu.streamlit.app/)  
*(Note: The dashboard is publicly accessible and updates every 60 seconds using live NOAA SWPC telemetry. If the app is in sleep mode due to inactivity, click the wake-up button to start it in ~15 seconds.)*

---

## 📌 Overview: Historical Training (NASA OMNI2) vs. Live Inference (NOAA SWPC)

* **Model Training & Evaluation (`NASA OMNI2`):** All forecasting models (`+1h`, `+2h`, `+3h`) were trained, validated, and tested exclusively on multi-decade historical hourly records from the **NASA OMNI2** database (which incorporates validated **Kyoto Dst** geomagnetic indices alongside interplanetary solar wind measurements).
* **Live Production Dashboard (`NOAA SWPC`):** To enable real-time space weather monitoring, the deployed web application ingests live telemetry feeds from the **NOAA Space Weather Prediction Center (SWPC)** (`kyoto-dst.json` and `propagated-solar-wind.json`), dynamically aligns them to hourly resolution, and computes the exact same physical and autoregressive features used during training.

---

## 🎯 Goal & Motivation

Severe geomagnetic storms driven by coronal mass ejections (CMEs) and high-speed solar wind streams pose significant risks to modern technological infrastructure, including:
* High-voltage power grids (geomagnetically induced currents),
* Satellite operations, orbital drag, and onboard electronics,
* Global Navigation Satellite Systems (GNSS/GPS) and high-frequency radio communications.

The **Disturbance Storm Time (Dst)** index is a primary measure of ring current intensity and geomagnetic storm severity. The goal of this project is to provide accurate, short-term multi-horizon forecasts (**+1h, +2h, and +3h ahead**) using real-time solar wind measurements from the **Sun-Earth L1 Lagrange point** (DSCOVR/ACE satellites) combined with live Kyoto Dst telemetry.

---

## ⚙️ Methodology & Architecture

1. **Chronological Data Splitting:** Trained and evaluated on **NASA OMNI2** hourly records using a strict **chronological train/validation/test split** (`1995–2015` train, `2016–2019` validation, `2020–present` test) to prevent temporal data leakage.
2. **Algorithm & Imbalance Handling:** Utilizes **XGBoost (`XGBRegressor`)** trained separately for each forecast horizon (`+1h`, `+2h`, `+3h`). Because extreme geomagnetic storms represent less than 0.2% of historical observations, custom **sample weighting** (`sample_weight`) was applied during training to prioritize accuracy during moderate ($\le -50\text{ nT}$) and intense ($\le -150\text{ nT}$) storm regimes.
3. **Real-Time Inference Pipeline:** A live **Streamlit** dashboard fetches real-time JSON feeds from **NOAA SWPC**, resamples incoming telemetry to hourly averages, computes physical coupling parameters and time lags on the fly, and refreshes predictions every 60 seconds.

---

## 🧬 Engineered Features (39 Inputs)

The models operate on **39 physical and autoregressive features** capturing both current magnetospheric conditions and recent temporal dynamics:

* **Geomagnetic History:** `Dst`, `Dst_lag1`, `Dst_lag2`, `Dst_lag3`, `Dst_lag4`, along with temporal rates of change (`Dst_diff1`, `Dst_diff3`).
* **Interplanetary Magnetic Field (IMF):** Total field magnitude `B` and GSM components `BX`, `BY`, `BZ`, each with historical lags (`_lag1`, `_lag2`, `_lag3`).
* **Solar Wind Plasma:** Bulk flow `Speed` ($V$) and proton `Density` ($n$), each with lags (`_lag1`, `_lag2`, `_lag3`).
* **Derived Physical Coupling Parameters:**
  * **Dynamic Flow Pressure:** $P_{\text{dyn}} = 1.6726 \times 10^{-6} \cdot n \cdot V^2\text{ [nPa]}$ (`Pressure` + `_lag1` to `_lag3`)
  * **Convective Electric Field:** $E_y = -V \cdot B_z \cdot 10^{-3}\text{ [mV/m]}$ (`E` + `_lag1` to `_lag3`)

---

## 📊 Test Set Evaluation Results (NASA OMNI2 Out-of-Sample)
### 1. Impact of Sample Weighting (`+1h` Horizon)

Standard unweighted regression optimizes global error dominated by quiet geomagnetic conditions (96.6% of test samples), severely underestimating extreme storm minima. Introducing regime-based sample weights reduces intense storm (`<= -150 nT`) error by **nearly 50%**, at the cost of a negligible `0.11 nT` MAE trade-off during quiet periods:

| Geomagnetic Regime (`y_true`) | Test Hours | MAE Unweighted [nT] | MAE Weighted [nT] | MAE Error Reduction | RMSE Unweighted [nT] | RMSE Weighted [nT] | RMSE Error Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Quiet / Weak** (`> -50 nT`) | 50,805 | 2.21 | **2.32** | -4.95% | 3.16 | **3.40** | -7.75% |
| **Moderate** (`(-150 nT, -50 nT]`) | 1,709 | 5.96 | **4.95** | **+16.83%** | 9.06 | **7.26** | **+19.85%** |
| **Intense / Severe** (`<= -150 nT`) | 93 | 34.36 | **17.82** | **+48.13%** | 47.01 | **25.09** | **+46.63%** |

### 2. Multi-Horizon Weighted Model Performance (`+1h` to `+3h`)

The models were evaluated on an out-of-sample test set (`2020–present`), stratified by geomagnetic storm intensity regimes:

| Forecast Horizon | Geomagnetic Regime (`y_true`) | Test Hours | MAE [nT] | RMSE [nT] |
| :---: | :--- | :---: | :---: | :---: |
| **+1h** | Quiet / Weak (`> -50 nT`) | 50,805 | **2.317** | **3.400** |
| **+1h** | Moderate (`(-150 nT, -50 nT]`) | 1,709 | **4.955** | **7.264** |
| **+1h** | Intense / Severe (`<= -150 nT`) | 93 | **17.820** | **25.086** |
| **+2h** | Quiet / Weak (`> -50 nT`) | 50,804 | **4.004** | **5.857** |
| **+2h** | Moderate (`(-150 nT, -50 nT]`) | 1,709 | **8.695** | **13.057** |
| **+2h** | Intense / Severe (`<= -150 nT`) | 93 | **27.165** | **39.968** |
| **+3h** | Quiet / Weak (`> -50 nT`) | 50,803 | **5.323** | **8.085** |
| **+3h** | Moderate (`(-150 nT, -50 nT]`) | 1,709 | **11.782** | **17.547** |
| **+3h** | Intense / Severe (`<= -150 nT`) | 93 | **39.733** | **57.613** |

---

## 🛠️ Tech Stack

* **Machine Learning:** `XGBoost`, `scikit-learn`, `SHAP` (model interpretability)
* **Data Processing:** `pandas`, `numpy`
* **Dashboard & Visualization:** `Streamlit`, `Plotly`
* **Data Sources:** `NASA OMNI2` (historical training/testing) & `NOAA SWPC JSON API` (live inference)
