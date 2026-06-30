import os
import json

targets = [
    ('SP500', 'V12'), ('NASDAQ', 'V7'), ('KOSPI', 'V3'),
    ('GOLD', 'V2'), ('10YUSB', 'V1'), ('DX', 'V1'),
    ('USDKRW', 'V2'), ('USDJPY', 'V1'), ('USDEUR', 'V1'), ('WTI', 'V1')
]

base_dir = '/Users/jwlee/project/pred_model'

for asset, ver in targets:
    target_dir = os.path.join(base_dir, asset, ver)
    notebook_path = os.path.join(target_dir, f"{asset}_{ver}_Interactive_Viewer.ipynb")
    
    if os.path.exists(notebook_path):
        with open(notebook_path, 'r') as f:
            nb = json.load(f)
            
        plot_cell = nb['cells'][2]['source']
        
        new_source = []
        for line in plot_cell:
            if "fig.add_trace(go.Scatter(" in line:
                new_source.extend([
                    "    fig.add_trace(go.Scatter(\n",
                    "        customdata=plot_df['Meta_Prob'],\n"
                ])
            elif "hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Price:</b> %{y:.2f}<extra></extra>'" in line:
                new_source.append("        hovertemplate='<b>Date:</b> %{x|%Y-%m-%d}<br><b>Price:</b> %{y:.2f}<br><b>Meta Prob:</b> %{customdata:.1%}<extra></extra>'\n")
            else:
                new_source.append(line)
                
        nb['cells'][2]['source'] = new_source
            
        with open(notebook_path, 'w') as f:
            json.dump(nb, f, indent=2)

print("Patched Meta Prob tooltip.")
