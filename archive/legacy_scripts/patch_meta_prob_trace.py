import os
import json

targets = [
    ('SP500', 'V12', 'SP500'), ('NASDAQ', 'V7', 'NASDAQ'), ('KOSPI', 'V3', 'KOSPI'),
    ('GOLD', 'V2', 'GOLD'), ('10YUSB', 'V1', '10YUSB'), ('DX', 'V1', 'DX'),
    ('USDKRW', 'V2', 'USDKRW'), ('USDJPY', 'V1', 'USDJPY'), ('USDEUR', 'V1', 'USDEUR'), ('WTI', 'V1', 'WTI')
]

base_dir = '/Users/jwlee/project/pred_model'

for asset, ver, name in targets:
    target_dir = os.path.join(base_dir, asset, ver)
    notebook_path = os.path.join(target_dir, f"{asset}_{ver}_Interactive_Viewer.ipynb")
    
    if os.path.exists(notebook_path):
        with open(notebook_path, 'r') as f:
            nb = json.load(f)
            
        plot_cell = nb['cells'][2]['source']
        new_source = []
        
        for line in plot_cell:
            # 1. Insert Meta Prob trace right before finding contiguous blocks
            if "# Find contiguous blocks of Custom_Signal" in line:
                new_source.extend([
                    "    fig.add_trace(go.Scatter(\n",
                    "        x=plot_df['Date'],\n",
                    "        y=plot_df['Meta_Prob'],\n",
                    "        mode='lines',\n",
                    "        name='Meta Prob',\n",
                    "        line=dict(color='purple', width=1, dash='dot'),\n",
                    "        yaxis='y2',\n",
                    "        hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Meta Prob:</b> %{y:.1%}<extra></extra>'\n",
                    "    ))\n",
                    "    \n"
                ])
                new_source.append(line)
            
            # 2. Insert yaxis2 into update_layout
            elif "yaxis_title=" in line:
                new_source.append(line)
                new_source.extend([
                    "        yaxis2=dict(\n",
                    "            title='Meta Probability',\n",
                    "            overlaying='y',\n",
                    "            side='right',\n",
                    "            range=[0, 1],\n",
                    "            tickformat='.0%'\n",
                    "        ),\n"
                ])
            else:
                new_source.append(line)
                
        nb['cells'][2]['source'] = new_source
            
        with open(notebook_path, 'w') as f:
            json.dump(nb, f, indent=2)

print("Added Meta Prob trace to all notebooks.")
