import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys

def plot_7_spreads():
    # Load data
    try:
        df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
        raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
        if raw.index.tz is not None: raw.index = raw.index.tz_localize(None)
        if df.index.tz is not None: df.index = df.index.tz_localize(None)
        df = df.join(raw[['Close']], how='inner')
    except Exception as e:
        print(f"Data Error: {e}")
        return

    # Filter date range
    start_date = pd.to_datetime('2024-01-01')
    end_date = pd.to_datetime('2027-12-31')
    pdf = df.loc[(df.index >= start_date) & (df.index <= end_date)].copy()
    
    if pdf.empty:
        print("Empty DataFrame for the selected date range.")
        return

    # Calculate 7 Spreads (ALL ABSOLUTE VALUES)
    # 1. Era Clashes 
    pdf['F6_Era_Clash'] = (pdf['SP500_M1980_F6'] - pdf['SP500_M2000_F6']).abs()
    pdf['F12_Era_Clash'] = (pdf['SP500_M1980_F12'] - pdf['SP500_M2000_F12']).abs()
    pdf['F24_Era_Clash'] = (pdf['SP500_M1980_F24'] - pdf['SP500_M2000_F24']).abs()
    
    # 2. Yield Curves
    pdf['1980_Yield'] = (pdf['SP500_M1980_F12'] - pdf['SP500_M1980_F24']).abs()
    pdf['2000_Yield'] = (pdf['SP500_M2000_F12'] - pdf['SP500_M2000_F24']).abs()
    
    # 3. Cross Spreads
    pdf['Cross_A'] = (pdf['SP500_M1980_F12'] - pdf['SP500_M2000_F24']).abs()
    pdf['Cross_B'] = (pdf['SP500_M2000_F12'] - pdf['SP500_M1980_F24']).abs()
    
    spreads = [
        ('F6_Era_Clash', 'F6 Era Clash (|80_F6 - 00_F6|) [Crisis Alarm]', 'red'),
        ('F12_Era_Clash', 'F12 Era Clash (|80_F12 - 00_F12|) [Momentum Engine]', 'orange'),
        ('F24_Era_Clash', 'F24 Era Clash (|80_F24 - 00_F24|) [Base Stability]', 'blue'),
        ('1980_Yield', '1980 Yield Curve (|80_F12 - 80_F24|)', 'cyan'),
        ('2000_Yield', '2000 Yield Curve (|00_F12 - 00_F24|) [Strongest Standalone]', 'lime'),
        ('Cross_A', 'Cross Spread A (|80_F12 - 00_F24|)', 'magenta'),
        ('Cross_B', 'Cross Spread B (|00_F12 - 80_F24|)', 'purple')
    ]

    plt.style.use('dark_background')
    fig, axes = plt.subplots(8, 1, figsize=(16, 24), sharex=True, gridspec_kw={'height_ratios': [2] + [1]*7})
    
    # Panel 0: S&P 500
    pdf['Close'] = pdf['Close'].interpolate(method='linear')
    axes[0].plot(pdf.index, pdf['Close'], color='white', lw=2)
    axes[0].set_title('S&P 500 Daily Price (2024 ~ Future)', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.2)
    
    # Plot each spread
    for i, (col, title, color) in enumerate(spreads, start=1):
        axes[i].plot(pdf.index, pdf[col], color=color, lw=1.5)
        axes[i].axhline(0, color='white', lw=1, alpha=0.5, linestyle='--')
        
        # Highlight extreme F6 values to show circuit breaker zones
        if col == 'F6_Era_Clash':
            axes[i].axhline(20, color='yellow', lw=1, linestyle=':', label='Warning > 20')
            axes[i].fill_between(pdf.index, 20, pdf[col], where=(pdf[col] >= 20), color='red', alpha=0.3)
            
        axes[i].set_title(title, fontsize=10, fontweight='bold', color=color)
        axes[i].grid(True, alpha=0.2)
        
    plt.tight_layout()
    plt.savefig('output/SP500_7_Spreads_Breakdown_2024.png', dpi=150, bbox_inches='tight')
    print("Chart saved to output/SP500_7_Spreads_Breakdown_2024.png")

if __name__ == "__main__":
    plot_7_spreads()
