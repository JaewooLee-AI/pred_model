import json
import os

def clone_sp500_notebook():
    base_dir = "/Users/jwlee/project/pred_model"
    src_nb_path = os.path.join(base_dir, 'pipeline', 'sp500', 'SP500_Consensus_Interactive_Viewer.ipynb')
    dst_nb_path = os.path.join(base_dir, 'pipeline', 'sp500', 'SP500_Strict_OOS_Interactive_Viewer.ipynb')
    
    if not os.path.exists(src_nb_path):
        print(f"[ERROR] Source SP500 notebook not found: {src_nb_path}")
        return
        
    print(f"Reading source notebook: {src_nb_path}")
    with open(src_nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    # Replace target data files inside notebook cells
    print("Modifying file names and markdown headers inside SP500 notebook...")
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            new_source = []
            for line in cell['source']:
                modified_line = line.replace('sp500_consensus_final.csv', 'sp500_strict_oos_final.csv')
                modified_line = modified_line.replace('SP500 Consensus Model', 'SP500 Strict OOS Model')
                new_source.append(modified_line)
            cell['source'] = new_source
            
        elif cell['cell_type'] == 'markdown':
            new_source = []
            for line in cell['source']:
                modified_line = line.replace('# SP500 Consensus Interactive Viewer', '# SP500 Strict Out-of-Sample Interactive Viewer')
                modified_line = modified_line.replace('SP500 Consensus Model', 'SP500 Strict OOS Model')
                new_source.append(modified_line)
            cell['source'] = new_source

    # We will inject a placeholder research note, which we will overwrite with exact values after the grid search completes.
    research_note_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📝 퀀트 리서치 노트: SP500 Freq_Bias 다차원 OOS 백테스팅 분석 결과\n",
            "\n",
            "(S&P 500 백테스팅이 완료되는 대로 실시간 계산된 최적의 bias_window 및 미분 가속도 퀀트 최적화 수치가 여기에 자동 기록됩니다.)"
        ]
    }

    # Inject right below the title cell (index 1)
    nb['cells'].insert(1, research_note_cell)
    
    with open(dst_nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        
    print(f"[SUCCESS] Cloned and customized isolated SP500 notebook created at: {dst_nb_path}")

if __name__ == "__main__":
    clone_sp500_notebook()
