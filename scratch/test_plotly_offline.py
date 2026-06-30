import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import ipywidgets as widgets

def main():
    try:
        df = pd.read_csv('KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv')
        
        # Test offline initialization
        pyo.init_notebook_mode(connected=False)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['Date'], y=df['KOSPI_Close']))
        
        # Test if we can generate HTML string or call iplot
        # pyo.iplot is normally called inside jupyter, but we can verify it doesn't crash
        print("Offline mode initialized and figure created successfully!")
    except Exception as e:
        print("Error during Plotly offline test:", e)

if __name__ == '__main__':
    main()
