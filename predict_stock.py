import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import os

def main():
    ticker_symbol = "AAPL"
    print(f"Loading historical data for {ticker_symbol} from Yahoo Finance...")
    
    # 1. Load historical data using the yfinance library
    ticker = yf.Ticker(ticker_symbol)
    data = ticker.history(period="5y") # Get 5 years of daily data
    
    if data.empty:
        print("Failed to download data. Please check your internet connection or ticker symbol.")
        return
        
    print(f"Data loaded successfully. Total trading days: {len(data)}")
    
    # 2. Prepare features and target
    # We want to predict the *next* day's close based on today's features.
    # Therefore, our target is the Close price shifted back by 1 (-1).
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Drop rows with NaN (the last row will have a NaN Next_Close)
    data.dropna(inplace=True)
    
    # Feature selection matching the instructions
    features = ["Open", "High", "Low", "Volume"]
    X = data[features]
    y = data['Next_Close']
    
    # Split the data into train and test sets
    # IMPORTANT: Setting shuffle=False to respect time series chronological order
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training set: Started from {X_train.index[0].date()} to {X_train.index[-1].date()} ({len(X_train)} days)")
    print(f"Testing set:  Started from {X_test.index[0].date()} to {X_test.index[-1].date()} ({len(X_test)} days)")
    
    # 3. Train a Random Forest model
    print("\nTraining Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Generate predictions on the test set
    predictions = model.predict(X_test)
    
    # Calculate performance metrics
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    print(f"Model Performance on Test Set - MSE: {mse:.2f}, MAE: {mae:.2f}")

    # 4. Plot actual vs predicted closing prices for comparison
    print("\nGenerating prediction plot...")
    plt.figure(figsize=(14, 7))
    plt.plot(y_test.index, y_test.values, label=f'Actual {ticker_symbol} Close Price', color='royalblue')
    plt.plot(y_test.index, predictions, label='Predicted Next-Day Close', color='darkorange', alpha=0.8)
    
    plt.title(f'{ticker_symbol} Stock Price Prediction (Random Forest)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price (USD)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save the plot dynamically
    plot_filename = f'{ticker_symbol}_stock_prediction.png'
    plt.savefig(plot_filename, bbox_inches='tight')
    print(f"Plot successfully saved as '{plot_filename}'")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    main()
