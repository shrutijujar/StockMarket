# Stock Price Prediction using ARIMA & LSTM

# ==========================
# 1. Import Libraries
# ==========================
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ==========================
# 2. Fetch Data
# ==========================
ticker = 'AAPL'  # Change stock ticker here
data = yf.download(ticker, start='2018-01-01', end='2023-01-01')
data = data[['Close']]
data.dropna(inplace=True)
print(data.head())

# ==========================
# 3. Split Data
# ==========================
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# ==========================
# 4. ARIMA Model
# ==========================
# Fit ARIMA (simple example, order can be tuned)
arima_model = ARIMA(train_data['Close'], order=(5,1,0))
arima_fit = arima_model.fit()
arima_pred = arima_fit.forecast(steps=len(test_data))

# Plot ARIMA Results
plt.figure(figsize=(12,5))
plt.plot(data.index, data['Close'], label='Actual Price')
plt.plot(test_data.index, arima_pred, label='ARIMA Predictions', color='red')
plt.title(f'{ticker} Stock Price Prediction using ARIMA')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.show()

# ARIMA Error
arima_rmse = np.sqrt(mean_squared_error(test_data['Close'], arima_pred))
print(f"ARIMA RMSE: {arima_rmse:.2f}")

# ==========================
# 5. LSTM Model
# ==========================
# Scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1,1))

# Create sequences
def create_sequences(dataset, time_step=60):
    X, y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

time_step = 60
X, y = create_sequences(scaled_data, time_step)

# Split
X_train, X_test = X[:train_size-time_step], X[train_size-time_step:]
y_train, y_test = y[:train_size-time_step], y[train_size-time_step:]

# Reshape for LSTM [samples, time_steps, features]
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build LSTM Model
lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1],1)))
lstm_model.add(LSTM(50))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer='adam', loss='mean_squared_error')

# Train Model
lstm_model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

# Predict
lstm_pred_scaled = lstm_model.predict(X_test)
lstm_pred = scaler.inverse_transform(lstm_pred_scaled)

# Plot LSTM Results
plt.figure(figsize=(12,5))
plt.plot(data.index, data['Close'], label='Actual Price')
plt.plot(test_data.index, lstm_pred, label='LSTM Predictions', color='green')
plt.title(f'{ticker} Stock Price Prediction using LSTM')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.show()

# LSTM Error
lstm_rmse = np.sqrt(mean_squared_error(test_data['Close'], lstm_pred))
print(f"LSTM RMSE: {lstm_rmse:.2f}")