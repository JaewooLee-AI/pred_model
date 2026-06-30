import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def calculate_drawdown_velocity(series, window):
    rolling_max = series.rolling(window=window, min_periods=1).max()
    drawdown = (series - rolling_max) / rolling_max
    
    # Calculate periods since maximum
    def periods_since_max(x):
        return len(x) - x.argmax() - 1

    days_since_max = series.rolling(window=window, min_periods=1).apply(periods_since_max, raw=True)
    # Avoid division by zero by setting velocity to 0 when days_since_max is 0
    velocity = np.where(days_since_max > 0, drawdown / days_since_max, 0)
    return pd.Series(velocity, index=series.index)

def build_features():
    print("GOLD Feature Engineering...")
    # Load raw data
    # Assuming the central GOLD.csv is in V3/models
    try:
        df = pd.read_csv('../../V3/models/GOLD.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. Drawdown Velocity (using 10, 20, 50 periods)
    df['DD_Velocity_10'] = calculate_drawdown_velocity(df['GOLD_Close'], 10)
    df['DD_Velocity_20'] = calculate_drawdown_velocity(df['GOLD_Close'], 20)
    df['DD_Velocity_50'] = calculate_drawdown_velocity(df['GOLD_Close'], 50)
    
    # 2. Price Acceleration (1st and 2nd derivatives of price)
    # Using simple differences (1 period) and moving average of differences to smooth
    df['Price_Velocity'] = df['GOLD_Close'].pct_change(1)
    df['Price_Velocity_Smooth'] = df['Price_Velocity'].rolling(3).mean()
    df['Price_Acceleration'] = df['Price_Velocity_Smooth'].diff(1)
    
    # 3. Distance from Extrema (Normalization from min/max)
    for window in [10, 20, 50]:
        roll_max = df['GOLD_Close'].rolling(window=window, min_periods=1).max()
        roll_min = df['GOLD_Close'].rolling(window=window, min_periods=1).min()
        df[f'Dist_From_Max_{window}'] = (df['GOLD_Close'] - roll_max) / roll_max
        df[f'Dist_From_Min_{window}'] = (df['GOLD_Close'] - roll_min) / roll_min

    # 4. Term Structure Spread
    # F6 = 6-week forecast, F24 = 24-week forecast
    if 'GOLD_M1980_F6' in df.columns and 'GOLD_M1980_F24' in df.columns:
        df['Spread_M1980_6_24'] = df['GOLD_M1980_F6'] - df['GOLD_M1980_F24']
    else:
        print("Warning: M1980 F6 or F24 not found for Term Structure Spread.")
        
    # 5. Model Disagreement Index
    if 'GOLD_M1980_F12' in df.columns and 'GOLD_M2000_F12' in df.columns:
        df['Disagreement_M1980_M2000_12'] = abs(df['GOLD_M1980_F12'] - df['GOLD_M2000_F12'])
    else:
        print("Warning: M1980_F12 or M2000_F12 not found for Disagreement Index.")

    # Save enriched data
    output_path = 'outputs/GOLD_Enriched.csv'
    df.to_csv(output_path, index=False)
    print(f"Feature engineering complete. Saved to {output_path}")
    print(df[['Date', 'GOLD_Close', 'DD_Velocity_20', 'Price_Acceleration', 'Spread_M1980_6_24', 'Disagreement_M1980_M2000_12']].tail())

if __name__ == "__main__":
    build_features()
