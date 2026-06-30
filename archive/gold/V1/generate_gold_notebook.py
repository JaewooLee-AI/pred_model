import nbformat as nbf
import os

def create_notebook():
    print("Generating GOLD V1 Viewer Notebook...")
    
    nb = nbf.v4.new_notebook()
    
    md_1 = """# 🚀 GOLD V1: Hybrid Residual & Dual-Pipeline Dashboard
본 대시보드는 `금 시장 예측 모델 개발 가이드라인`을 기반으로 설계된 최고급 모델의 결과를 시각화합니다.
1. **하이브리드 잔차 학습 (Hybrid Residual Learning)**: 선형 트렌드 외삽(거시 우상향) + XGBoost 잔차 예측(V자 파동)
2. **이중 파이프라인 (Dual-Pipeline Ensemble)**: 
    * Model A (장기 뷰, 1995~, 결측치 없는 M1980 전용)
    * Model B (단기 밀도, 2008~, M1980+M2000 결합)
3. **삼중 장벽 & V자형 피처**: 미시구조 모멘텀을 포착하는 앙상블 블렌딩"""
    
    code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
try:
    df_fit_a = pd.read_csv('outputs/GOLD_Model_A_Fit.csv', parse_dates=['Date'])
    df_fit_b = pd.read_csv('outputs/GOLD_Model_B_Fit.csv', parse_dates=['Date'])
    df_future = pd.read_csv('outputs/GOLD_Future_Predictions.csv', parse_dates=['Date'])
except Exception as e:
    print(f"Error loading outputs. Ensure the pipeline scripts have been run. {e}")
    df_fit_a, df_fit_b, df_future = None, None, None"""

    code_2 = """if df_fit_a is not None:
    # Set up Interactive Plot
    # Slider for historical viewing vs full trajectory
    min_date = df_fit_a['Date'].min()
    max_date = df_future['Date'].max()

    date_range_slider = widgets.SelectionRangeSlider(
        options=[d.date() for d in pd.concat([df_fit_a['Date'], df_future['Date']]).sort_values().unique()],
        index=(0, len(pd.concat([df_fit_a['Date'], df_future['Date']]).unique())-1),
        description='기간 선택',
        layout={'width': '800px'}
    )

    def plot_gold_trajectory(start_date, end_date):
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        # Slices
        a_slice = df_fit_a[(df_fit_a['Date'] >= start_date) & (df_fit_a['Date'] <= end_date)]
        b_slice = df_fit_b[(df_fit_b['Date'] >= start_date) & (df_fit_b['Date'] <= end_date)]
        fut_slice = df_future[(df_future['Date'] >= start_date) & (df_future['Date'] <= end_date)]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2.5, 1]})
        
        # =======================
        # Plot 1: Price Trajectory & Hybrid Fit with BULL/BEAR Regime
        # =======================
        if not fut_slice.empty:
            # Create a unified DataFrame for background shading
            df_all = pd.concat([a_slice, fut_slice]).drop_duplicates(subset=['Date']).sort_values('Date').reset_index(drop=True)
            
            # Combine signals: historical Triple-Barrier, future Ensemble Prob
            def get_signal(row):
                if pd.notna(row.get('Ensemble_Bull_Prob')):
                    return 1.0 if row['Ensemble_Bull_Prob'] >= 0.5 else 0.0
                elif pd.notna(row.get('Triple_Barrier_Signal')):
                    return 1.0 if row['Triple_Barrier_Signal'] == 1 else 0.0
                return np.nan
                
            df_all['Final_Signal'] = df_all.apply(get_signal, axis=1)
            
            # Plot Price
            ax1.plot(df_all['Date'], df_all['GOLD_Close'], color='black', linewidth=2, label='Actual GOLD Price')
            
            # Hybrid fits
            if not a_slice.empty:
                ax1.plot(a_slice['Date'], a_slice['Model_A_Price_Fit'], color='blue', alpha=0.5, label='Hybrid Fit (Model A: 1995~)')
            if not b_slice.empty:
                ax1.plot(b_slice['Date'], b_slice['Model_B_Price_Fit'], color='purple', alpha=0.5, label='Hybrid Fit (Model B: 2008~)')
                
            # Future predictions (V2: Restored now that autoregressive simulation is stabilized)
            ax1.plot(fut_slice['Date'], fut_slice['Ensemble_Price_Pred'], color='red', linewidth=3, label='Dual-Pipeline Ensemble Future (V2)')
            from matplotlib.patches import Patch
            
            for i in range(len(df_all) - 1):
                x1, x2 = df_all['Date'].iloc[i], df_all['Date'].iloc[i+1]
                sig = df_all['Final_Signal'].iloc[i]
                if pd.isna(sig): continue
                
                is_up = sig == 1.0
                is_future = pd.isna(df_all['GOLD_Close'].iloc[i])
                
                color = 'lightcoral' if is_up else 'lightblue'
                alpha = 0.4 if is_up else 0.2
                hatch = '////' if is_future else 'none'
                ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
                
            red_patch = Patch(color='lightcoral', alpha=0.4, label='Bull/Up (Invest)')
            blue_patch = Patch(color='lightblue', alpha=0.2, label='Neutral/Down (Cash)')
            future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
            
            handles, labels = ax1.get_legend_handles_labels()
            handles.extend([red_patch, blue_patch, future_patch])
            ax1.legend(handles=handles, loc='upper left')
            ax1.set_title(f'GOLD Hybrid Residual Price Projection & BULL/BEAR Regime | {start_date.date()} ~ {end_date.date()}')
            ax1.set_ylabel('Price (USD)')
            ax1.grid(True, alpha=0.3)
        else:
            # If no future slice, just plot history
            if not a_slice.empty:
                ax1.plot(a_slice['Date'], a_slice['GOLD_Close'], color='black', linewidth=1.5, label='Actual GOLD Price')
                ax1.plot(a_slice['Date'], a_slice['Model_A_Price_Fit'], color='blue', alpha=0.5, label='Hybrid Fit (Model A: 1995~)')
            ax1.set_title(f'GOLD Hybrid Residual Price Projection | {start_date.date()} ~ {end_date.date()}')
            ax1.set_ylabel('Price (USD)')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
        
        # =======================
        # Plot 2: Ensemble Probability (Bull Prob)
        # =======================
        if not fut_slice.empty:
            ax2.plot(fut_slice['Date'], fut_slice['Ensemble_Bull_Prob'], color='red', linewidth=2, label='Ensemble BULL Probability')
            ax2.axhline(0.5, color='black', linestyle=':')
            ax2.fill_between(fut_slice['Date'], 0.5, fut_slice['Ensemble_Bull_Prob'], 
                             where=fut_slice['Ensemble_Bull_Prob'] >= 0.5, color='lightcoral', alpha=0.4)
            ax2.fill_between(fut_slice['Date'], 0.5, fut_slice['Ensemble_Bull_Prob'], 
                             where=fut_slice['Ensemble_Bull_Prob'] < 0.5, color='lightblue', alpha=0.4)
                             
            ax2.set_title('BULL / BEAR Probability (Future)')
            ax2.set_ylabel('Probability')
            ax2.set_ylim(0, 1)
            ax2.legend(loc='lower left')
            ax2.grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.show()

    def update_plot(date_range):
        plot_gold_trajectory(date_range[0], date_range[1])
        
    widgets.interact(update_plot, date_range=date_range_slider);
"""
    
    nb.cells = [
        nbf.v4.new_markdown_cell(md_1),
        nbf.v4.new_code_cell(code_1),
        nbf.v4.new_code_cell(code_2)
    ]
    
    with open('GOLD_V1_Viewer.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Notebook 'GOLD_V1_Viewer.ipynb' created successfully.")

if __name__ == "__main__":
    create_notebook()
