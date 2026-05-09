import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def fetch_market_data(ticker_symbol, start_date, end_date):
    print(f"Fetching data for {ticker_symbol}...")
    data = yf.download(ticker_symbol, start=start_date, end=end_date)
    
    print("Engineering features (SMA_20, SMA_50)...")
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data.dropna(inplace=True)
    return data

def preprocess_data(data, sequence_length=60):
    print("\nScaling data and creating time-series sequences...")
    
    # 1. Select the columns for the AI: Price, Volume, and our engineered averages
    features = ['Close', 'Volume', 'SMA_20', 'SMA_50']
    dataset = data[features].values
    
    # 2. Scale values to 0-1 so 'Volume' doesn't overwhelm 'Price'
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    X = [] # Input sequences (60 days)
    y = [] # Target prices (the 61st day)
    
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i]) 
        y.append(scaled_data[i, 0]) # Target is the 'Close' price
        
    return np.array(X), np.array(y), scaler

if __name__ == "__main__":
    # Fetch Data
    df = fetch_market_data("AAPL", "2024-01-01", "2026-05-01")
    
    # Preprocess Data
    X, y, scaler = preprocess_data(df, sequence_length=60)
    
    print("\n--- Preprocessing Successful ---")
    print(f"X shape (Inputs): {X.shape} -> (Samples, Days, Features)")
    print(f"y shape (Target): {y.shape} -> (Samples)")