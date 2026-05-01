import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# 1. Define Tickers and Timeframe
tickers = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS']
end_date = datetime.now()
start_date = end_date - timedelta(days=2*365)

# --- UPDATED DATA ACQUISITION ---

# 1. Fetch Data with auto_adjust=True
# This automatically handles stock splits and dividends into the 'Close' column
raw_data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

# 2. Data Cleaning
# Now we use 'Close' because auto_adjust=True moved the adjusted prices there
if 'Close' in raw_data.columns:
    df = raw_data['Close'].copy()
else:
    # Fallback in case the structure is different
    print("Columns found:", raw_data.columns)
    df = raw_data.copy()

# Handling missing values
# Handling missing values (The modern Pandas way)
df = df.ffill().bfill()

print("Data successfully fetched and cleaned!")
# Compute Daily Returns
returns = df.pct_change().dropna()

# Compute 30-day and 90-day Rolling Averages for a specific stock (e.g., Reliance)
reliance_ma = pd.DataFrame({
    'Price': df['RELIANCE.NS'],
    'MA30': df['RELIANCE.NS'].rolling(window=30).mean(),
    'MA90': df['RELIANCE.NS'].rolling(window=90).mean()
})

# Annualized Volatility Calculation
# We multiply daily standard deviation by the square root of 252 (trading days in a year)
daily_std = returns.std()
annualized_vol = daily_std * np.sqrt(252) * 100 # Expressed as a percentage

print("\n--- Annualized Volatility (%) ---")
print(annualized_vol.sort_values(ascending=False))


# Set the visual style
sns.set_style('whitegrid')
plt.figure(figsize=(15, 10))

# Subplot 1: Price Trends
plt.subplot(2, 1, 1)
for ticker in tickers:
    plt.plot(df[ticker], label=ticker)
plt.title('2-Year Price Trends (NSE Top 5)', fontsize=14)
plt.ylabel('Adjusted Close Price (INR)')
plt.legend()

# Subplot 2: Correlation Heatmap
plt.subplot(2, 1, 2)
correlation_matrix = returns.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Inter-Stock Correlation Heatmap', fontsize=14)

plt.tight_layout()
plt.show()



