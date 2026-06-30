import nbformat as nbf

nb = nbf.v4.new_notebook()
nb['cells'] = []

nb['cells'].append(nbf.v4.new_markdown_cell('# NASDAQ V15 Experimental: Hybrid Primary + Meta Labeling\n\nThis notebook contains the complete pipeline for V15 applied to NASDAQ.'))

scripts = [
    '1_v15_dtw_prep.py',
    '2_v15_features.py',
    '3_v15_hybrid_primary.py',
    '4_v15_meta_labeling.py'
]

titles = [
    'Step 0: DTW Prep (Backfill)',
    'Step 1: Feature Engineering',
    'Step 2: Hybrid Primary Model (Ridge + XGBoost)',
    'Step 3: Triple Barrier Method & Meta-Labeling'
]

for script, title in zip(scripts, titles):
    nb['cells'].append(nbf.v4.new_markdown_cell('## ' + title))
    with open(script, 'r') as f:
        code = f.read()
    nb['cells'].append(nbf.v4.new_code_cell(code))
    nb['cells'].append(nbf.v4.new_code_cell('if __name__ == "__main__":\n    main()'))

nb['cells'].append(nbf.v4.new_markdown_cell('## Step 4: Interactive Visualization'))

interactive_code = """import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
import warnings
warnings.filterwarnings('ignore')

def plot_interactive(start_year, end_year):
    df = pd.read_csv('outputs/nasdaq_v15_final.csv', index_col='Date', parse_dates=True)
    
    start_date = f'{int(start_year)}-01-01'
    end_date = f'{int(end_year)}-12-31'
    
    df_plot = df[(df.index >= start_date) & (df.index <= end_date)].copy()
    
    if len(df_plot) == 0:
        print("No data in this range.")
        return
        
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
    
    ax1.plot(df_plot.index, df_plot['NASDAQ_Close'], label='True NASDAQ Close', color='black', linewidth=2)
    ax1.plot(df_plot.index, df_plot['V15_Predicted_Close'], label='V15 Hybrid Prediction', color='blue', linestyle='--', linewidth=2)
    ax1.set_title(f'NASDAQ V15 Experimental: Hybrid Trend-Residual Extrapolation ({start_year} ~ {end_year})')
    ax1.set_ylabel('NASDAQ Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(df_plot.index, df_plot['Meta_Probability'] * 100, label='Meta Probability (Success Rate %)', color='purple', linewidth=1.5)
    ax2.axhline(50, color='red', linestyle='--', alpha=0.5, label='50% Threshold')
    
    ax2.fill_between(df_plot.index, 0, df_plot['Meta_Probability'] * 100, where=(df_plot['Primary_Side'] == 1) & (df_plot['Meta_Probability'] > 0.5), color='green', alpha=0.2, label='High Prob Long')
    ax2.fill_between(df_plot.index, 0, df_plot['Meta_Probability'] * 100, where=(df_plot['Primary_Side'] == -1) & (df_plot['Meta_Probability'] > 0.5), color='red', alpha=0.2, label='High Prob Short')
    
    ax2.set_title('Meta Model Confidence Score (Using F6 & VOL4_F6)')
    ax2.set_ylabel('Probability (%)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

try:
    df_temp = pd.read_csv('outputs/nasdaq_v15_final.csv', index_col='Date', parse_dates=True)
    min_year = df_temp.index.year.min()
    max_year = df_temp.index.year.max()
except:
    min_year, max_year = 1990, 2030

range_slider = widgets.IntRangeSlider(
    value=[2023, max_year],
    min=min_year,
    max=max_year,
    step=1,
    description='Year Range:',
    continuous_update=False,
    layout=widgets.Layout(width='80%')
)

out = widgets.interactive_output(
    lambda r: plot_interactive(r[0], r[1]), 
    {'r': range_slider}
)
display(range_slider, out)
"""
nb['cells'].append(nbf.v4.new_code_cell(interactive_code))

with open('NASDAQ_V15_Hybrid_Meta_Model.ipynb', 'w') as f:
    nbf.write(nb, f)
print('Notebook generated.')
