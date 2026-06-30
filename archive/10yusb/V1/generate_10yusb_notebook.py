import pandas as pd
import nbformat as nbf
import os

def create_notebook():
    print("Generating 10YUSB V2 Viewer Notebook...")
    
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # Cell 1: Markdown
    cells.append(nbf.v4.new_markdown_cell("""# 10YUSB V3 Market Regime Prediction Dashboard
This dashboard visualizes the 10-Year US Treasury Bond yield regime predictions using the V3 Walk-Forward Multi-Class Dual-Pipeline Ensemble Model.
- **Red Background:** High probability of UP regime (Yields increasing)
- **Blue Background:** High probability of DOWN regime (Yields decreasing)
- **No Background (White):** SIDEWAYS regime (Yields flat/noisy)
*Note: The V3 model introduces Synthetic Proxy Close, White Theme, M2000 Transfer Learning, and precise target leakage prevention.*"""))

    # Cell 2: Imports
    cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import ipywidgets as widgets
from IPython.display import display
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')"""))

    # Cell 3: Load Data
    cells.append(nbf.v4.new_code_cell("""# Load Data
df_labeled = pd.read_csv('outputs/10YUSB_Labeled.csv')
df_labeled['Date'] = pd.to_datetime(df_labeled['Date'])

# V2: We only have Ensemble predictions which cover both historical (from walk-forward) and future!
df_all = pd.read_csv('outputs/10YUSB_Future_Predictions.csv')
df_all['Date'] = pd.to_datetime(df_all['Date'])

# Merge Close price back
df_all = pd.merge(df_all, df_labeled[['Date', '10YUSB_Close']], on='Date', how='left')

"""))

    # Cell 4: Plot
    cells.append(nbf.v4.new_code_cell("""def plot_dashboard(date_range):
    start_date_str, end_date_str = date_range
    start_date = pd.to_datetime(start_date_str)
    end_date = pd.to_datetime(end_date_str)
    
    fig, ax1 = plt.subplots(figsize=(18, 8))
    
    mask = (df_all['Date'] >= start_date) & (df_all['Date'] <= end_date)
    plot_df = df_all[mask].reset_index(drop=True)
    
    # Plot historical actual yields
    ax1.plot(plot_df['Date'], plot_df['10YUSB_Close'], color='black', linewidth=2, label='10YUSB Yield (Proxy in Future)')

    # Background shading based on probability
    from matplotlib.patches import Patch

    for i in range(len(plot_df) - 1):
        sd = plot_df['Date'].iloc[i]
        ed = plot_df['Date'].iloc[i+1]
        
        p_up = plot_df['Ensemble_Prob_UP'].iloc[i]
        p_side = plot_df['Ensemble_Prob_SIDE'].iloc[i]
        p_down = plot_df['Ensemble_Prob_DOWN'].iloc[i]
        
        if pd.isna(p_up):
            continue
            
        # Determine winning class
        max_p = max(p_up, p_side, p_down)
        
        is_future = (plot_df['Date'].dt.year.iloc[i] >= 2026)
        hatch_style = '//' if is_future else None
        
        if max_p == p_up and p_up > 0.4:
            # Bull/UP regime (Red)
            alpha = min(p_up, 0.8)
            ax1.axvspan(sd, ed, facecolor='red', alpha=alpha, hatch=hatch_style)
        elif max_p == p_down and p_down > 0.4:
            # Bear/DOWN regime (Blue)
            alpha = min(p_down, 0.8)
            ax1.axvspan(sd, ed, facecolor='dodgerblue', alpha=alpha, hatch=hatch_style)
        # If SIDEWAYS wins or probabilities are too mixed, we leave it white (no shading)

    ax1.set_title(f'10YUSB V3 Yield Regime Prediction ({start_date_str} ~ {end_date_str})', fontsize=16)
    ax1.set_ylabel('10-Year Yield (%)', fontsize=12)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.5, color='gray')

    legend_elements = [
        Patch(facecolor='red', alpha=0.5, label='UP Regime (Prob > Others)'),
        Patch(facecolor='dodgerblue', alpha=0.5, label='DOWN Regime (Prob > Others)'),
        Patch(facecolor='white', edgecolor='black', alpha=0.5, label='SIDEWAYS Regime / Noise'),
        Patch(facecolor='gray', hatch='//', label='Future Prediction Window (Synthetic Proxy)')
    ]
    ax1.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    plt.show()

# Interactive Slider
dates = df_all['Date'].dt.strftime('%Y-%m-%d').tolist()

date_slider = widgets.SelectionRangeSlider(
    options=dates,
    index=(0, len(dates)-1),
    description='기간 선택',
    layout={'width': '800px'},
    readout=False
)

readout_label = widgets.Label(value=f"{dates[0]}-{dates[-1]}")

def update_readout(*args):
    readout_label.value = f"{date_slider.value[0]}-{date_slider.value[1]}"

date_slider.observe(update_readout, 'value')

ui = widgets.HBox([date_slider, readout_label])
out = widgets.interactive_output(plot_dashboard, {'date_range': date_slider})

display(ui, out)
"""))

    nb['cells'] = cells
    
    with open('10YUSB_V1_Viewer.ipynb', 'w') as f:
        nbf.write(nb, f)
        
    print("Notebook '10YUSB_V1_Viewer.ipynb' created successfully.")

if __name__ == "__main__":
    create_notebook()
