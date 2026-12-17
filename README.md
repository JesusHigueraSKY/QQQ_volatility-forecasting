# QQQ 5-Day Volatility Forecasting with Neural Networks

Forecasting the 5-day realized volatility of QQQ (the Nasdaq-100 ETF) with an LSTM in PyTorch.
The model reads the last 60 trading days (11 features per day) and predicts the annualized
volatility of the next 5 trading days.

**Main result:** on the 2024–2026 test set, the LSTM improves QLIKE by ~13% over the HAR-RV
benchmark (Diebold–Mariano p = 0.012) and beats HAR-RV in all 5 walk-forward blocks.

| Model (test, 2024–2026) | QLIKE ↓ | RMSE | MAE | R² |
|---|---|---|---|---|
| **LSTM (final, V1)** | **0.358** | 0.091 | 0.063 | 0.28 |
| GARCH(1,1) | 0.403 | 0.099 | 0.066 | 0.14 |
| HAR-RV (benchmark) | 0.410 | 0.100 | 0.070 | 0.13 |

## Try it in Google Colab (no installation)
Open `volatilidad_qqq.ipynb` in Colab, go to the last cell, pick a date and run it.

## Run it locally (Python 3.12+)
```bash
git clone https://github.com/JesusHigueraSKY/QQQ_volatility-forecasting
cd QQQ_volatility-forecasting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo.py                      # forecast for the latest date in the data
python demo.py --fecha 2025-04-02   # forecast for any trading day
```
Example output for 2 Apr 2025 (right before the tariff shock): LSTM 29.0%, HAR-RV 25.2%,
realized 101.2%. Like every model that only sees past prices, it does not anticipate sudden shocks.

To retrain the final model from scratch (5 seeds, under a minute on CPU): `python entrenar_v1.py`

## Repository
| File | What it does |
|---|---|
| `volatilidad_qqq.ipynb` | Full analysis: data, features, benchmarks, experiments V0–V4, tests |
| `modelo.py` | Feature engineering and the LSTM architecture |
| `modelo_v1.pt` | Trained weights of the final model (5 seeds) |
| `demo.py` | Forecast for any date from the command line |
| `entrenar_v1.py` | Retrains the final model and prints test metrics |
| `HistoricalData_*.csv` | Daily QQQ data from Nasdaq, Nov 2016 – Nov 2026 |

## Team
Built with Montserrat Carrera Leal and Luis López Horcasitas
([original repository](https://github.com/moonleaal/qqq-volatility-forecasting)).
My part: data collection and cleaning, exploratory analysis, and the implementation, training
and evaluation of the LSTM in PyTorch.
