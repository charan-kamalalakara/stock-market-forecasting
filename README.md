📈 Stock Market Price Forecasting using Prophet

This project implements an end-to-end time series forecasting system to predict future stock prices for multiple companies.
The system automatically fetches historical market data, trains forecasting models, evaluates performance, and visualizes predictions through an interactive Streamlit dashboard.

🎯 Objective

To help a financial institution predict future stock prices using historical data and statistical time-series modeling in order to support optimized trading strategies and risk-aware decision making.

🛠️ Tech Stack

Python

Facebook Prophet (time series forecasting)

Streamlit (interactive dashboard)

Pandas & NumPy (data processing)

yfinance (stock market data source)

Matplotlib (visualization)

scikit-learn (model evaluation)

🚀 Features

📊 Automatic stock data fetching (Yahoo Finance)

🔮 Time series forecasting using Prophet

🔁 Multi-company forecast comparison

📉 Technical indicators:

Moving Average (MA)

Relative Strength Index (RSI)

📐 Model evaluation:

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

🖥️ Interactive Streamlit web application

📂 Project Structure
stock-market-forecasting/
│
├── app.py              # Streamlit application
├── stock.py            # Offline model experimentation script
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
└── .gitignore

▶️ How to Run Locally
1️⃣ Clone the repository
git clone https://github.com/charan-kamalakara/stock-market-forecasting.git
cd stock-market-forecasting

2️⃣ Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit app
streamlit run app.py


The application will open in your browser at:

http://localhost:8501

📈 Forecasting Approach

Historical stock data is fetched automatically using Yahoo Finance

Data is preprocessed into Prophet-compatible format (ds, y)

Prophet models are trained dynamically for selected companies

Future stock prices are predicted along with confidence intervals

Technical indicators are computed to support trading insights

📊 Sample Use-Cases

Stock price trend analysis

Medium-term investment planning

Comparative analysis of multiple companies

Educational demonstration of time series forecasting

🔮 Future Enhancements

Deployment on Streamlit Cloud

Advanced technical indicators (MACD, Bollinger Bands)

Deep learning models (LSTM, GRU)

News-based sentiment analysis

Portfolio-level forecasting

👨‍💻 Author

Charan Kamalakara
GitHub: https://github.com/charan-kamalakara

⭐ Acknowledgements

Yahoo Finance

Facebook Prophet

Streamlit Community