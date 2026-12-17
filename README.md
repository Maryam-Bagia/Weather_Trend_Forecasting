# Global Weather Trend Forecasting & Environmental Analytics

> **PM Accelerator Mission — Product Manager Accelerator (PM Accelerator)**  
> *"The Product Manager Accelerator Program is designed to support PM professionals through every stage of their career. From students looking for entry-level jobs to Directors looking to take on a leadership role, our program has helped over hundreds of students fulfill their career aspirations. By making industry-leading tools and education available to individuals from all backgrounds, we level the playing field for future product leaders."*  
> Official Website: [https://www.pmaccelerator.io/](https://www.pmaccelerator.io/) | LinkedIn: [https://www.linkedin.com/school/pmaccelerator/](https://www.linkedin.com/school/pmaccelerator/)

---

## Project Overview

End-to-end, reproducible Data Science & Machine Learning pipeline analyzing the **World / Global Weather Repository** (`43,884` observations across `210` countries and `248` cities from `2024-05-16` to `2024-12-29`, `41` raw columns).

### Engineering & Statistical Highlights
- **Raw Data Preservation & Auditable Preprocessing** (`src/preprocessing.py`): Preserves `data/GlobalWeatherRepository.csv` untouched, resolves sentinel negative pollutant codes (`-9999` in CO & SO2) and physically impossible sensor errors (`2963.2 kph` wind spike), preserves legitimate severe storms (`272.2 kph`) and high-pollution episodes (`PM2.5 = 1614.1`), preserves valid place names like `Nan` (Thailand), and filters incomplete snapshot days (`2024-07-21`, `2024-12-29`) before interpolating calendar gaps (`2024-07-22`).
- **Comprehensive Exploratory Data Analysis** (`src/eda.py`): Distributions, daily rolling trends, humidity & wind patterns, correlation matrix, monthly profiles, and standardized outlier spread.
- **Strictly Causal Time-Series Forecasting & Chronological CV** (`src/forecasting.py`):
  - **11 benchmarked models**: Naive Persistence (`t-1`), 7-Day Moving Average, Ridge Regression Baseline, Holt-Winters Exponential Smoothing, SARIMAX `(1,1,1)(1,0,1,7)`, Random Forest, HistGradientBoosting, XGBoost, LightGBM, Hybrid Top-3 Ensemble, and Stacking Ridge Ensemble.
  - **Strict 3-Way Chronological Split + 4-Fold Expanding-Window `TimeSeriesSplit` CV**: All ensemble weights are optimized exclusively on the pre-test validation split—never on the holdout test set.
  - **Empirical Rolling-Origin Conformal Residual Bands**: Horizon-dependent prediction bands calibrated on `20` pre-test rolling origins (nominal `80%`, observed `80.4%` for temperature and `87.1%` for precipitation), clearly distinguished from parametric confidence intervals.
- **Explainable Anomaly Detection & Model Interpretability** (`src/advanced_analytics.py`):
  - Multivariate Isolation Forest (`contamination=0.02`) + 14-day Rolling Z-Score, categorized into `Genuine Extreme Weather Event` (`613`), `Severe Air Quality Episode` (`265`), and `Sensor Error / Invalid Reading` (`3`).
  - Chronological holdout **Permutation Importance** evaluated directly on trained forecasting models and cross-sectional physical temperature drivers.
- **Automated Testing** (`tests/`): `14` deterministic `pytest` unit and leakage-detection tests requiring zero external API calls.

---

## Verified Holdout Test Results

| Target | Model | MAE | RMSE | Pct Error | R² | Directional Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Mean Temp (°C)** | **SARIMAX (1,1,1)(1,0,1,7)** | 0.2275 | **0.2897** | 1.26% (MAPE) | **0.7816** | 57.14% |
| **Global Mean Temp (°C)** | **XGBoost (Residual Target)** | **0.2166** | 0.2950 | **1.20%** (MAPE) | 0.7735 | 57.14% |
| **Global Mean Temp (°C)** | **Random Forest (Residual Target)** | 0.2206 | 0.2952 | 1.22% (MAPE) | 0.7732 | **59.52%** |
| **Global Mean Temp (°C)** | **Ensemble (Hybrid Top-3)** | 0.2240 | 0.3016 | 1.24% (MAPE) | 0.7632 | **59.52%** |
| **Global Mean Precip (mm)** | **Ridge Regression (Baseline)** | **0.0272** | **0.0377** | **22.49%** (sMAPE) | **0.0988** | **73.81%** |
| **Global Mean Precip (mm)** | **SARIMAX (1,1,1)(1,0,1,7)** | 0.0303 | 0.0403 | 24.96% (sMAPE) | -0.0310 | 66.67% |
| **Global Mean Precip (mm)** | **Ensemble (Stacking Ridge)** | 0.0324 | 0.0416 | 26.62% (sMAPE) | -0.0998 | 64.29% |

*Note*: On both targets, the top single model (`SARIMAX` for temperature; regularized `Ridge Regression` for noisy global precipitation) slightly outperformed the ensembles on Test RMSE—reported transparently rather than forcing an ensemble win.

---

## Project Structure

```text
Weather_Trend_Forecasting/
├── app.py                              # Interactive Streamlit Dashboard (8 analytical tabs + CSV downloads)
├── main.py                             # End-to-end preprocessing, training, interpretability & report runner
├── download_data.py                    # Reproducible dataset downloader
├── requirements.txt                    # Python dependencies (Python >= 3.10, tested on 3.11.9)
├── README.md
├── data/
│   ├── GlobalWeatherRepository.csv     # Raw dataset (preserved untouched)
│   └── processed/                      # Cleaned, normalized, daily, anomaly, interpretability & forecast outputs
├── models/                             # Saved best ML forecaster artifacts (.joblib)
├── notebooks/
│   └── Weather_Trend_Forecasting.ipynb # Executed end-to-end Jupyter Notebook
├── reports/
│   ├── Weather_Trend_Forecasting_Report.html  # 18-section self-contained HTML technical report
│   ├── Weather_Trend_Forecasting_Report.md    # 18-section Markdown technical report
│   └── figures/                        # Saved high-resolution visualizations
├── src/
│   ├── config.py                       # Paths, seed, constants & PM Accelerator mission
│   ├── data_loader.py                  # Schema validation, discovery & downloader
│   ├── preprocessing.py                # Cleaning, sensor/sentinel isolation, auditing & daily aggregation
│   ├── eda.py                          # Exploratory visualizations & observations
│   ├── advanced_analytics.py           # Explainable anomaly detection, interpretability & domain analyses
│   ├── forecasting.py                  # Causal features, chronological CV, 11 models & conformal bands
│   └── reporting.py                    # 18-section HTML & Markdown report builder
└── tests/
    ├── test_data_and_preprocessing.py
    ├── test_forecasting_and_leakage.py
    └── test_anomaly_and_interpretability.py
```

---

## Reproducible Setup & Execution Commands

### 1. Environment Setup (Python 3.10+, tested on 3.11.9)
```powershell
cd C:\Personal_Projects\Weather_Trend_Forecasting
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Acquire Dataset (if `data/GlobalWeatherRepository.csv` is not already present)
```powershell
python download_data.py
```

### 3. Run Automated Unit & Data-Leakage Tests
```powershell
pytest -v tests
```

### 4. Run Full Preprocessing, Model Training, Interpretability & Report Generation
```powershell
python main.py
```

### 5. Launch the Interactive Streamlit Dashboard
```powershell
streamlit run app.py
```

### 6. Open the Technical Report or Notebook
- **HTML Technical Report**: Open `reports/Weather_Trend_Forecasting_Report.html` in any browser.
- **Jupyter Notebook**:
  ```powershell
  jupyter notebook notebooks/Weather_Trend_Forecasting.ipynb
  ```

---

Built by Maryam Bagia.
