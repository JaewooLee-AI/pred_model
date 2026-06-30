import pandas as pd
import numpy as np
import plotly.graph_objects as go
import ipywidgets as widgets

def main():
    try:
        df = pd.read_csv('KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Test creating FigureWidget
        fig = go.FigureWidget()
        fig.add_trace(go.Scatter(x=df['Date'], y=df['KOSPI_Close']))
        print("Successfully created go.FigureWidget. No errors!")
    except Exception as e:
        print("Error creating FigureWidget:", e)

if __name__ == '__main__':
    main()
