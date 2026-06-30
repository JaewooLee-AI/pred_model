import json
import os

def clone_and_localize_notebook():
    src_path = "/Users/jwlee/project/pred_model/pipeline/usdkrw/USDKRW_Consensus_Interactive_Viewer.ipynb"
    dest_path = "/Users/jwlee/project/pred_model/pipeline/gold/GOLD_Consensus_Interactive_Viewer.ipynb"
    
    if not os.path.exists(src_path):
        print(f"Source notebook not found at {src_path}")
        return
        
    with open(src_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    # Replacements to perform on the cells
    # We will search and replace in the source lines of all code and markdown cells
    for cell in nb.get('cells', []):
        source = cell.get('source', [])
        new_source = []
        for line in source:
            # Substitutions
            line = line.replace('usdkrw', 'gold')
            line = line.replace('USDKRW', 'GOLD')
            line = line.replace('USD/KRW', 'GOLD')
            line = line.replace('Exchange Rate', 'Gold Price')
            line = line.replace('Won/Dollar', 'Gold Spot Price ($)')
            new_source.append(line)
        cell['source'] = new_source
        
    with open(dest_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        
    print(f"Successfully generated personalized GOLD Consensus Viewer at: {dest_path}")

if __name__ == "__main__":
    clone_and_localize_notebook()
