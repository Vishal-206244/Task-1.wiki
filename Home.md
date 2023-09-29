
pip install numpy pandas matplotlib yfinance scikit-learn tensorflow


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Define the stock symbol and download historical data
stock_symbol = "AAPL"
start_date = "2010-01-01"
end_date = "2021-01-01"

data = yf.download(stock_symbol, start=start_date, end=end_date)

# Extract the 'Close' prices
data = data[['Close']]

# Normalize the data
scaler = MinMaxScaler()
data['Close'] = scaler.fit_transform(data['Close'].values.reshape(-1, 1))

# Split data into training and testing sets
train_size = int(len(data) * 0.8)
train_data = data[:train_size]
test_data = data[train_size:]

# Prepare the data for LSTM
def create_sequences(data, seq_length):
    sequences = []
    targets = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
        targets.append(data[i+seq_length])
    return np.array(sequences), np.array(targets)

seq_length = 10  # Adjust this sequence length as needed
X_train, y_train = create_sequences(train_data.values, seq_length)
X_test, y_test = create_sequences(test_data.values, seq_length)

# Build the LSTM model
model = Sequential()
model.add(LSTM(units=50, activation='relu', input_shape=(seq_length, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(X_train, y_train, epochs=50, batch_size=32)

# Make predictions
predictions = model.predict(X_test)

# Inverse transform the predictions to get the actual stock prices
predictions = scaler.inverse_transform(predictions)

# Plot the actual vs. predicted prices
plt.figure(figsize=(12, 6))
plt.plot(test_data.index[seq_length:], test_data['Close'].values[seq_length:], label='Actual Prices')
plt.plot(test_data.index[seq_length:], predictions, label='Predicted Prices')
plt.legend()
plt.title(f'{stock_symbol} Stock Price Prediction')
plt.show()

