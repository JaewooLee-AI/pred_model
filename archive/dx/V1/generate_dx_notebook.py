import nbformat as nbf
import pandas as pd
import os

def generate_notebook():
    print("Generating DX Viewer Notebook...")
    
    cells = []
    
    # Cell 1: Markdown
    cells.append(nbf.v4.new_markdown_cell("""# DX (Dollar Index) Market Regime Prediction Dashboard
This dashboard visualizes the US Dollar Index (DXY) yield regime predictions using the Hybrid Walk-Forward Multi-Class Ensemble Model.
- **Red Background:** High probability of UP regime (Index increasing)
- **Blue Background:** High probability of DOWN regime (Index decreasing)
- **No Background (White):** SIDEWAYS regime (Index flat/noisy)
*Note: The model introduces Synthetic Proxy Close, White Theme, M2000 Transfer Learning, and precise target leakage prevention.*"""))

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
try:
    df_all = pd.read_csv('outputs/DX_Future_Predictions.csv')
    df_all['Date'] = pd.to_datetime(df_all['Date'])
except Exception as e:
    print(f"Error loading data: {e}")"""))

    # Cell 4: Plotting Function
    cells.append(nbf.v4.new_code_cell("""def plot_dashboard(start_year, end_year):
    mask = (df_all['Date'].dt.year >= start_year) & (df_all['Date'].dt.year <= end_year)
    plot_df = df_all[mask].reset_index(drop=True)
    
    if plot_df.empty:
        print("No data in this range.")
        return
        
    fig, ax1 = plt.subplots(figsize=(16, 7))
    
    # Plot historical actual close
    ax1.plot(plot_df['Date'], plot_df['DX_Close'], color='black', linewidth=2, label='DX Close (Proxy in Future)')

    from matplotlib.patches import Patch
    
    for i in range(len(plot_df)-1):
        sd = plot_df['Date'].iloc[i]
        ed = plot_df['Date'].iloc[i+1]
        
        p_up = plot_df['Final_Prob_UP'].iloc[i]
        p_down = plot_df['Final_Prob_DOWN'].iloc[i]
        p_side = plot_df['Final_Prob_SIDEWAYS'].iloc[i]
        
        is_future = sd.year >= 2026
        hatch_style = '//' if is_future else None
        
        # Color logic
        max_p = max(p_up, p_down, p_side)
        if max_p == p_up and p_up > 0.35:
            # Bull/UP regime (Red)
            alpha = min(p_up, 0.8)
            ax1.axvspan(sd, ed, facecolor='red', alpha=alpha, hatch=hatch_style)
        elif max_p == p_down and p_down > 0.35:
            # Bear/DOWN regime (Blue)
            alpha = min(p_down, 0.8)
            ax1.axvspan(sd, ed, facecolor='dodgerblue', alpha=alpha, hatch=hatch_style)
        # SIDEWAYS leaves it white

    ax1.set_title(f'DX Hybrid Regime Prediction ({start_year} ~ {end_year})', fontsize=16)
    ax1.set_ylabel('Dollar Index (DXY)', fontsize=12)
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
    plt.show()"""))

    # Cell 5: Widget Setup
    cells.append(nbf.v4.new_code_cell("""# Interactive Slider
min_y = df_all['Date'].dt.year.min()
max_y = df_all['Date'].dt.year.max()

range_slider = widgets.IntRangeSlider(
    value=[min_y, max_y],
    min=min_y,
    max=max_y,
    step=1,
    description='Years:',
    continuous_update=False,
    layout=widgets.Layout(width='800px')
)

widgets.interactive(plot_dashboard, start_year=range_slider.value[0], end_year=range_slider.value[1])
ui = widgets.VBox([range_slider])
out = widgets.interactive_output(lambda r: plot_dashboard(r[0], r[1]), {'r': range_slider})
display(ui, out)"""))

    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    
    out_path = "DX_Viewer.ipynb"
    with open(out_path, 'w') as f:
        nbf.write(nb, f)
    print(f"Notebook '{out_path}' created successfully.")

if __name__ == "__main__":
    generate_notebook()
