import json
import os

def modify_notebook_for_soft_threshold(notebook_path):
    if not os.path.exists(notebook_path):
        print(f"[WARNING] Notebook not found: {notebook_path}")
        return False
        
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb_json = json.load(f)
        
    modified = False
    for cell in nb_json.get('cells', []):
        if cell.get('cell_type') == 'code':
            source_lines = cell.get('source', [])
            new_lines = []
            cell_modified = False
            
            for line in source_lines:
                # Target lines to replace:
                # 1. Custom_Signal * Meta_Probability -> Primary_Side * (Meta_Probability - threshold)
                if "plot_df['Signal_Energy'] = plot_df['Custom_Signal'] * plot_df['Meta_Probability']" in line:
                    indent = line.split("plot_df['Signal_Energy']")[0]
                    new_line = (
                        f"{indent}# 대안 A: 가중 바이어스(Soft-thresholding) 수식 적용 (0선 플랫 왜곡 해소)\n"
                        f"{indent}plot_df['Signal_Energy'] = plot_df['Primary_Side'] * (plot_df['Meta_Probability'] - threshold)\n"
                    )
                    new_lines.append(new_line)
                    cell_modified = True
                    modified = True
                elif 'plot_df["Signal_Energy"] = plot_df["Custom_Signal"] * plot_df["Meta_Probability"]' in line:
                    indent = line.split("plot_df[\"Signal_Energy\"]")[0]
                    new_line = (
                        f"{indent}# 대안 A: 가중 바이어스(Soft-thresholding) 수식 적용 (0선 플랫 왜곡 해소)\n"
                        f"{indent}plot_df['Signal_Energy'] = plot_df['Primary_Side'] * (plot_df['Meta_Probability'] - threshold)\n"
                    )
                    new_lines.append(new_line)
                    cell_modified = True
                    modified = True
                else:
                    new_lines.append(line)
            
            if cell_modified:
                cell['source'] = new_lines
                
    if modified:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb_json, f, ensure_ascii=False, indent=1)
        print(f"[SUCCESS] Successfully modified {os.path.basename(notebook_path)} for Soft-Thresholding.")
        return True
    else:
        print(f"[INFO] No matching target lines found in {os.path.basename(notebook_path)}")
        return False

def main():
    notebooks = [
        "/Users/jwlee/project/pred_model/pipeline/kospi/KOSPI_Consensus_Interactive_Viewer.ipynb",
        "/Users/jwlee/project/pred_model/pipeline/sp500/SP500_Consensus_Interactive_Viewer.ipynb",
        "/Users/jwlee/project/pred_model/pipeline/usdkrw/USDKRW_Consensus_Interactive_Viewer.ipynb"
    ]
    
    for nb in notebooks:
        modify_notebook_for_soft_threshold(nb)

if __name__ == "__main__":
    main()
