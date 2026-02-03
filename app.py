import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from prophet import Prophet
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Technical Indicator Functions

def compute_moving_average(series, window=20):
    return series.rolling(window=window).mean()


def compute_rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi



# App title
st.title("📈 Stock Market Price Forecasting")

st.write(
    "This application automatically fetches historical stock data "
    "and predicts future prices using Facebook Prophet."
)

# Company selection dropdown
ticker = st.selectbox(
    "Select a company",
    [
        "AAPL",      # Apple
        "GOOGL",     # Google
        "MSFT",      # Microsoft
        "AMZN",      # Amazon
        "TSLA",      # Tesla
        "META",      # Meta
        "INFY",      # Infosys
        "TCS.NS"     # Tata Consultancy Services (NSE)
    ]
)

st.write(f"### Selected Company: {ticker}")

st.subheader("🔁 Compare Multiple Companies")

compare_tickers = st.multiselect(
    "Select companies to compare",
    ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META", "INFY", "TCS.NS"],
    default=["AAPL", "MSFT"]
)


# STEP 2: Fetch stock data automatically

st.subheader("📊 Historical Stock Data")

@st.cache_data
def load_stock_data(ticker):
    data = yf.download(
        ticker,
        start="2018-01-01",
        end=pd.Timestamp.today().strftime("%Y-%m-%d")
    )
    return data


data = load_stock_data(ticker)

if data.empty:
    st.error("No data found for the selected company.")
    st.stop()

# Show raw data
st.write("Raw data (last 5 rows):")
st.dataframe(data.tail())


# STEP 3: Prepare data for Prophet

st.subheader("📈 Historical Stock Price Trend")

# Reset index to bring Date into a column
df = data.reset_index()

# Extract Close price safely from MultiIndex
close_series = df[('Close', ticker)]

# Create Prophet-compatible dataframe
df_prophet = pd.DataFrame({
    'ds': pd.to_datetime(df['Date']),
    'y': pd.to_numeric(close_series, errors='coerce')
})

# Drop missing values
df_prophet.dropna(inplace=True)

# Show prepared data
st.write("Prepared data (last 5 rows):")
st.dataframe(df_prophet.tail())

# Plot historical prices
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(df_prophet['ds'], df_prophet['y'])
ax.set_title(f"{ticker} Historical Closing Prices")
ax.set_xlabel("Date")
ax.set_ylabel("Close Price")

st.pyplot(fig)

# ENHANCEMENT 4: Technical Indicators

st.subheader("📉 Technical Indicators")

# Calculate indicators
df_prophet['MA_20'] = compute_moving_average(df_prophet['y'], window=20)
df_prophet['RSI_14'] = compute_rsi(df_prophet['y'], window=14)

# Plot Moving Average
fig_ma, ax_ma = plt.subplots(figsize=(10, 5))
ax_ma.plot(df_prophet['ds'], df_prophet['y'], label="Close Price")
ax_ma.plot(df_prophet['ds'], df_prophet['MA_20'], label="20-Day MA")
ax_ma.set_title(f"{ticker} Price with Moving Average")
ax_ma.set_xlabel("Date")
ax_ma.set_ylabel("Price")
ax_ma.legend()

st.pyplot(fig_ma)

# Plot RSI
fig_rsi, ax_rsi = plt.subplots(figsize=(10, 4))
ax_rsi.plot(df_prophet['ds'], df_prophet['RSI_14'], label="RSI", color="orange")
ax_rsi.axhline(70, linestyle="--", color="red", label="Overbought")
ax_rsi.axhline(30, linestyle="--", color="green", label="Oversold")
ax_rsi.set_title(f"{ticker} RSI Indicator")
ax_rsi.set_xlabel("Date")
ax_rsi.set_ylabel("RSI")
ax_rsi.legend()

st.pyplot(fig_rsi)



# STEP 4: Train Prophet model

st.subheader("🤖 Model Training")

@st.cache_resource
def train_prophet_model(df_prophet):
    model = Prophet(
        weekly_seasonality=True,
        yearly_seasonality=True
    )
    model.fit(df_prophet)
    return model


with st.spinner("Training Prophet model..."):
    model = train_prophet_model(df_prophet)

st.success("Prophet model trained successfully!")

# ENHANCEMENT 1: Model Evaluation

st.subheader("📐 Model Evaluation")

# Train-test split (time-based)
split_ratio = 0.8
split_index = int(len(df_prophet) * split_ratio)

train_df = df_prophet.iloc[:split_index]
test_df = df_prophet.iloc[split_index:]

# Train model on training data
eval_model = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=True
)
eval_model.fit(train_df)

# Create future dataframe for test period
future_eval = eval_model.make_future_dataframe(periods=len(test_df))
forecast_eval = eval_model.predict(future_eval)

# Align predictions with test data
y_true = test_df['y'].values
y_pred = forecast_eval['yhat'].iloc[-len(test_df):].values

# Calculate metrics
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))


# Display metrics
st.metric("MAE (Mean Absolute Error)", f"{mae:.2f}")
st.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f}")


# STEP 5: Forecast future stock prices

st.subheader("🔮 Future Stock Price Forecast")

# User input for forecast horizon
future_days = st.slider(
    "Select number of days to forecast",
    min_value=30,
    max_value=365,
    value=180,
    step=30
)

# Create future dataframe
future = model.make_future_dataframe(periods=future_days)

# Generate forecast
forecast = model.predict(future)

# Show forecast data
st.write("Forecast results (last 5 rows):")
st.dataframe(
    forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail()
)


# Plot forecast
fig1 = model.plot(forecast)
plt.title(f"{ticker} Stock Price Forecast")
st.pyplot(fig1)


# Plot forecast components
fig2 = model.plot_components(forecast)
st.pyplot(fig2)

# ENHANCEMENT 3: Multi-company comparison

if len(compare_tickers) >= 2:
    st.subheader("📊 Multi-Company Forecast Comparison")

    fig, ax = plt.subplots(figsize=(10, 5))

    for comp in compare_tickers:
        comp_data = yf.download(
            comp,
            start="2018-01-01",
            end=pd.Timestamp.today().strftime("%Y-%m-%d")
        )

        if comp_data.empty:
            continue

        comp_df = comp_data.reset_index()
        close_series = comp_df[('Close', comp)]

        comp_prophet_df = pd.DataFrame({
            'ds': pd.to_datetime(comp_df['Date']),
            'y': pd.to_numeric(close_series, errors='coerce')
        }).dropna()

        comp_model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True
        )
        comp_model.fit(comp_prophet_df)

        future = comp_model.make_future_dataframe(periods=90)
        forecast = comp_model.predict(future)

        ax.plot(
            forecast['ds'],
            forecast['yhat'],
            label=comp
        )

    ax.set_title("90-Day Forecast Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Price")
    ax.legend()

    st.pyplot(fig)
else:
    st.info("Select at least two companies to compare.")

