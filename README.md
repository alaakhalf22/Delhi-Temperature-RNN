# Delhi Temperature Forecasting with a Simple RNN

Machine Learning course project: predicting the **next day's mean temperature in Delhi** from the previous 20 days, using a simple recurrent neural network (RNN) built with **PyTorch**.

The project compares two versions of the same model:
- **Univariate**: the model sees only the past temperatures.
- **Multivariate**: the model also sees humidity and wind speed.

## Dataset

[Daily Climate time series data (Delhi)](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data), daily weather in Delhi from **2013-01-01 to 2017-01-01** (1,462 days).

| Column | Meaning |
|---|---|
| `date` | day |
| `meantemp` | mean temperature (°C), **the target** |
| `humidity` | humidity (%) |
| `wind_speed` | wind speed (km/h) |
| `meanpressure` | air pressure (hPa), not used |

The notebook uses `DailyDelhiClimateTrain.csv`. `DailyDelhiClimateTest.csv` (2017-01-01 to 2017-04-24) is included for reference.

## Method

1. **Data check**: no missing values, and the dates are in time order.
2. **Features**: `meantemp`, `humidity`, `wind_speed`.
3. **Chronological split**: the first 80% of days for training (1,169) and the last 20% for testing (293). The data is not shuffled, so the model never sees the future.
4. **Scaling**: `MinMaxScaler`, fitted on the training part only.
5. **Sliding windows**: each sample is 20 consecutive days, and its label is the temperature on day 21.
   This gives 1,149 training and 273 test samples.
6. **Model**: `nn.RNN` with 16 hidden units, followed by a linear layer on the last time step.
7. **Training**: MSE loss, Adam (lr = 0.001), batch size 32, 40 epochs, fixed seed (42).
8. **Evaluation**: predictions are converted back to °C and scored with MAE and RMSE.

## Results

| Experiment | Parameters | Train time (s) | Train MSE | Test MSE | MAE (°C) | RMSE (°C) |
|---|---|---|---|---|---|---|
| Univariate (temperature only) | 321 | 7.90 | 0.00294 | 0.00297 | 1.385 | 1.784 |
| Multivariate (temp + humidity + wind) | 353 | 9.67 | 0.00274 | 0.00284 | **1.379** | **1.743** |

- After 40 epochs both models predict the next day's temperature to within about **1.4 °C** on average.
  After only one epoch the error was about 10.7 °C, which shows how much training mattered.
- Adding humidity and wind speed improves the result slightly (RMSE 1.784 → 1.743 °C).
  It costs 32 more parameters and a little more training time.
- Train and test errors are almost the same, so the model is not overfitting.

## How to run

```bash
pip install numpy pandas scikit-learn torch jupyter
jupyter notebook MachineLearingProject.ipynb
```

Keep the CSV files in the same folder as the notebook.

## Tools

Python · PyTorch · pandas · NumPy · scikit-learn · Jupyter Notebook
