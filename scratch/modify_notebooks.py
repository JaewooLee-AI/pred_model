import json
import os

def modify_notebook(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return
        
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    modified = False
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            source_str = "".join(source)
            
            # Check if this cell contains the update_plot function
            if 'def update_plot(' in source_str and 'make_subplots' in source_str:
                print(f"Found plotting cell in {os.path.basename(file_path)}")
                
                # 1. Inject Frequency Bias Calculation
                old_calc = "plot_df['Cumulative_Bias'] = plot_df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()\n"
                new_calc = (
                    "plot_df['Cumulative_Bias'] = plot_df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()\n"
                    "        \n"
                    "        # 빈도 바이어스 계산 (Frequency Bias)\n"
                    "        raw_bull = (plot_df['Primary_Side'] == 1).rolling(window=bias_window, min_periods=1).sum()\n"
                    "        raw_bear = (plot_df['Primary_Side'] == -1).rolling(window=bias_window, min_periods=1).sum()\n"
                    "        plot_df['Freq_Bias'] = (raw_bull - raw_bear) / bias_window\n"
                )
                
                # 2. Modify make_subplots specs for secondary_y in Row 2
                old_subplots = 'specs=[[{"secondary_y": True}], [{"secondary_y": False}]]'
                new_subplots = 'specs=[[{"secondary_y": True}], [{"secondary_y": True}]]'
                
                # 3. Add Frequency Bias Scatter Trace
                # We locate the end of neg_bias trace to insert the freq_bias trace right after
                old_neg_trace = (
                    "            fillcolor='rgba(231, 76, 60, 0.2)',\n"
                    "            hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Cumulative Bias:</b> %{y:.2f}<extra></extra>'\n"
                    "        ), row=2, col=1)"
                )
                
                new_neg_trace = (
                    "            fillcolor='rgba(231, 76, 60, 0.2)',\n"
                    "            hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Cumulative Bias:</b> %{y:.2f}<extra></extra>'\n"
                    "        ), row=2, col=1)\n"
                    "        \n"
                    "        # ⑤-1. 방향 일관성 빈도 바이어스 선 추가 (우측 y축)\n"
                    "        fig.add_trace(go.Scatter(\n"
                    "            x=plot_df['Date'],\n"
                    "            y=plot_df['Freq_Bias'],\n"
                    "            mode='lines',\n"
                    "            name='방향 일관성 (Freq Bias)',\n"
                    "            line=dict(color='#ff7f0e', width=1.5, dash='dashdot'),\n"
                    "            hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Freq Bias:</b> %{y:.1%}<extra></extra>'\n"
                    "        ), row=2, col=1, secondary_y=True)"
                )
                
                # 4. Update Y-axes formatting
                old_yaxes = "fig.update_yaxes(title_text='Cumulative Bias', gridcolor='#333333', row=2, col=1)"
                new_yaxes = (
                    "fig.update_yaxes(title_text='Cumulative Bias', gridcolor='#333333', row=2, col=1, secondary_y=False)\n"
                    "        fig.update_yaxes(title_text='Freq Bias', range=[-1.1, 1.1], tickformat='.0%', gridcolor='#444444', row=2, col=1, secondary_y=True)"
                )
                
                # Apply replacements in source_str
                # Note: We must be very precise. We will check if changes are already applied.
                if 'Freq_Bias' in source_str:
                    print("Frequency Bias modifications already exist in this cell.")
                    continue
                
                temp_str = source_str
                if old_calc in temp_str:
                    temp_str = temp_str.replace(old_calc, new_calc)
                else:
                    print("Warning: Could not find old_calc pattern")
                    
                if old_subplots in temp_str:
                    temp_str = temp_str.replace(old_subplots, new_subplots)
                else:
                    print("Warning: Could not find old_subplots pattern")
                    
                if old_neg_trace in temp_str:
                    temp_str = temp_str.replace(old_neg_trace, new_neg_trace)
                else:
                    print("Warning: Could not find old_neg_trace pattern")
                    
                if old_yaxes in temp_str:
                    temp_str = temp_str.replace(old_yaxes, new_yaxes)
                else:
                    print("Warning: Could not find old_yaxes pattern")
                
                # Split back into lines
                # Plotly JSON cells usually expect trailing \n for each element except the last
                new_source = []
                lines = temp_str.split('\n')
                for i, line in enumerate(lines):
                    if i < len(lines) - 1:
                        new_source.append(line + '\n')
                    else:
                        new_source.append(line)
                
                cell['source'] = new_source
                modified = True
                break
                
    if modified:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(f"Successfully modified and saved {os.path.basename(file_path)}")
    else:
        print(f"No modifications were made to {os.path.basename(file_path)}")

if __name__ == "__main__":
    kospi_viewer = "/Users/jwlee/project/pred_model/pipeline/kospi/KOSPI_Consensus_Interactive_Viewer.ipynb"
    sp500_viewer = "/Users/jwlee/project/pred_model/pipeline/sp500/SP500_Consensus_Interactive_Viewer.ipynb"
    
    modify_notebook(kospi_viewer)
    modify_notebook(sp500_viewer)
