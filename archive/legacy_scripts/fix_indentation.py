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
        
        in_kma_block = False
        for line in plot_cell:
            if "if kma_display == 'KMA ON'" in line:
                in_kma_block = True
                new_source.append(line)
            elif "start_idx = None" in line:
                in_kma_block = False
                new_source.append(line)
            elif in_kma_block and line.startswith("    fig.add_trace("):
                new_source.append("        fig.add_trace(go.Scatter(\n")
            elif in_kma_block and line.startswith("        customdata="):
                new_source.append("            customdata=plot_df['Meta_Prob'],\n")
            elif in_kma_block and line.startswith("        ))"):
                new_source.append("        ))\n")
            else:
                new_source.append(line)
                
        nb['cells'][2]['source'] = new_source
            
        with open(notebook_path, 'w') as f:
            json.dump(nb, f, indent=2)

print("Fixed KMA trace indentation.")
