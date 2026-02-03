# stock.py
# Time Series Forecasting for Stock Market Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
import yfinance as yf

# STEP 2: Load stock data from Yahoo Finance

# Choose a company (example: Apple)
ticker = "AAPL"

# Download historical data
data = yf.download(
    ticker,
    start="2018-01-01",
    end="2024-01-01"
)

# Display first few rows
print(data.head())

# Check columns
print("\nColumns available:")
print(data.columns)

# STEP 3: Prepare data for Prophet (MultiIndex SAFE)

df = data.reset_index()

# Correctly extract Close price from MultiIndex columns
close_series = df[('Close', ticker)]

df_prophet = pd.DataFrame({
    'ds': pd.to_datetime(df['Date']),
    'y': pd.to_numeric(close_series, errors='coerce')
})

# Remove missing values
df_prophet.dropna(inplace=True)

print("\nProphet-ready data:")
print(df_prophet.head())

print("\nData types:")
print(df_prophet.dtypes)


# STEP 3B: Visualize historical stock prices

plt.figure(figsize=(10, 5))
plt.plot(df_prophet['ds'], df_prophet['y'])
plt.title(f"{ticker} Stock Price History")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.show()


# STEP 4: Build and train Prophet model

model = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=True
)

model.fit(df_prophet)

print("\nProphet model trained successfully")

# STEP 5: Forecast future stock prices

# Number of days to predict into the future
future_days = 180  # ~6 months

# Create future dataframe
future = model.make_future_dataframe(periods=future_days)

# Generate forecast
forecast = model.predict(future)

# Display forecast results
print("\nForecast output:")
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

# Plot forecast
model.plot(forecast)
plt.title(f"{ticker} Stock Price Forecast")
plt.show()

# Plot forecast components
model.plot_components(forecast)
plt.show()
