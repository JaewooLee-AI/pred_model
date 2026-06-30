#!/usr/bin/env python
# coding: utf-8
"""
Project KOSPI Future Trajectory based on KOSPI_v2 Ensemble Score
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load base KOSPI data
kospi_data_path = 'output/KOSPI.csv'
forecast_data_path = 'output/KOSPI_Ensemble_Forecast.csv'

df_kospi = pd.read_csv(kospi_data_path, index_col='Date', parse_dates=True)
df_forecast = pd.read_csv(forecast_data_path, index_col='Date', parse_dates=True)

# 1. Find the last actual KOSPI Close price and date
kospi_actual = df_kospi['KOSPI_Close'].dropna()
last_date = kospi_actual.index[-1]
last_price = kospi_actual.iloc[-1]

# 2. Extract future forecast scores (from last_date onwards)
future_forecast = df_forecast[df_forecast.index > last_date].copy()

# 3. Calculate expected weekly return using a scaling factor
scale_factor = 0.0015  # Tuned to give realistic looking volatility
future_forecast['Weekly_Return'] = (future_forecast['KOSPI_v2'] - 50) * scale_factor

# 4. Project future trajectory
future_prices = []
current_price = last_price
for ret in future_forecast['Weekly_Return']:
    current_price = current_price * (1 + ret)
    future_prices.append(current_price)

future_forecast['Projected_Price'] = future_prices

# Combine for plotting (last 1 year of actuals + future projection)
past_1yr_date = last_date - pd.DateOffset(years=1)
past_actual = kospi_actual[kospi_actual.index >= past_1yr_date]

# 5. Plotting
plt.style.use('dark_background')
fig, ax1 = plt.subplots(figsize=(14, 7))

# Plot past actuals (Blue solid line)
ax1.plot(past_actual.index, past_actual.values, color='royalblue', linewidth=2.5, label='Actual KOSPI (Past 1 Year)')

# Plot future projection (Orange dashed line)
proj_dates = [last_date] + list(future_forecast.index)
proj_prices = [last_price] + future_prices
ax1.plot(proj_dates, proj_prices, color='darkorange', linewidth=2.5, linestyle='--', label='Projected Trajectory (Next 50 Weeks)')

# Add background color based on Ensemble Score momentum
ax2 = ax1.twinx()
ax2.plot(future_forecast.index, future_forecast['KOSPI_v2'], color='gray', alpha=0, label='_nolegend_') # invisible line to set scale
ax2.set_ylim(0, 100)
ax2.axhline(50, color='gray', linestyle=':', alpha=0.5)

# Fill background regions in the future based on score
y1, y2 = ax1.get_ylim()
for i in range(len(future_forecast)-1):
    d1 = future_forecast.index[i]
    d2 = future_forecast.index[i+1]
    score = future_forecast['KOSPI_v2'].iloc[i]
    
    if score >= 50:
        ax1.axvspan(d1, d2, color='green', alpha=0.1 + ((score-50)/200))
    else:
        ax1.axvspan(d1, d2, color='red', alpha=0.1 + ((50-score)/200))

ax1.set_title('KOSPI Future Price Trajectory Projected from Hybrid Ensemble', fontsize=16, color='white', pad=20)
ax1.set_ylabel('KOSPI Price Level', fontsize=12, color='white')
ax2.set_ylabel('Ensemble Momentum Score (0-100)', fontsize=12, color='gray')

# Annotations
ax1.scatter([last_date], [last_price], color='white', s=80, zorder=5)
ax1.annotate(f'Current\\n{last_price:.0f}', xy=(last_date, last_price), xytext=(-50, 20),
             textcoords='offset points', color='white', fontweight='bold', fontsize=11,
             arrowprops=dict(arrowstyle="->", color='white'))

final_date = future_forecast.index[-1]
final_price = future_prices[-1]
ax1.scatter([final_date], [final_price], color='darkorange', s=80, zorder=5)
ax1.annotate(f'Projected\\n{final_price:.0f}', xy=(final_date, final_price), xytext=(10, 20),
             textcoords='offset points', color='darkorange', fontweight='bold', fontsize=11,
             arrowprops=dict(arrowstyle="->", color='darkorange'))

ax1.grid(True, linestyle='--', alpha=0.2)
ax1.legend(loc='upper left', fontsize=11)

plt.tight_layout()
plt.savefig('output/KOSPI_Trajectory_Forecast.png', dpi=300, bbox_inches='tight', facecolor='#111111')
print("Saved trajectory plot to output/KOSPI_Trajectory_Forecast.png")
