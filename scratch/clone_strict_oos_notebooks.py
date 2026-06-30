import os
import json
import shutil

def clone_and_restore_notebooks():
    base_dir = "/Users/jwlee/project/pred_model"
    
    # 1. Paths definitions
    gold_orig = os.path.join(base_dir, 'pipeline', 'gold', 'GOLD_Consensus_Interactive_Viewer.ipynb')
    gold_oos = os.path.join(base_dir, 'pipeline', 'gold', 'GOLD_Strict_OOS_Interactive_Viewer.ipynb')
    
    usdkrw_orig = os.path.join(base_dir, 'pipeline', 'usdkrw', 'USDKRW_Consensus_Interactive_Viewer.ipynb')
    usdkrw_oos = os.path.join(base_dir, 'pipeline', 'usdkrw', 'USDKRW_Strict_OOS_Interactive_Viewer.ipynb')
    
    # --- Part A: Create clean Strict OOS notebooks ---
    # Copy GOLD orig to gold strict OOS
    shutil.copyfile(gold_orig, gold_oos)
    # Patch gold strict OOS load file and title
    with open(gold_oos, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            for i, line in enumerate(source):
                if 'gold_consensus_final.csv' in line:
                    source[i] = line.replace('gold_consensus_final.csv', 'gold_strict_oos_final.csv')
    with open(gold_oos, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Created brand new OOS notebook: {gold_oos}")
    
    # Copy USDKRW orig to usdkrw strict OOS
    shutil.copyfile(usdkrw_orig, usdkrw_oos)
    # Patch usdkrw strict OOS load file and title
    with open(usdkrw_oos, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            for i, line in enumerate(source):
                if 'usdkrw_consensus_final.csv' in line:
                    source[i] = line.replace('usdkrw_consensus_final.csv', 'usdkrw_strict_oos_final.csv')
    with open(usdkrw_oos, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Created brand new OOS notebook: {usdkrw_oos}")
    
    # --- Part B: Restore original notebooks title (In-sample consensus title) ---
    def restore_orig_title(orig_path, name):
        with open(orig_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'markdown':
                source = cell.get('source', [])
                if any('Strict' in line or 'OOS' in line for line in source):
                    new_source = [
                        f"# {name} Consensus 대화형 분석 뷰어 (In-sample)\n",
                        "\n",
                        f"본 쥬피터 노트북은 {name} 인샘플(In-sample) 전체 과거 기간에 최적화된 Ridge + XGBoost 메타 분류기 기반의 컨센서스 바이어스 데이터를 시각화합니다.\n",
                        "\n",
                        "- **연도 슬라이더(Year Range Slider)**를 조절해 역사적 특정 구간을 확대하여 검증할 수 있습니다.\n",
                        "- **임계값 슬라이더(Meta Threshold Slider)**를 변경함에 따라 실시간으로 매매 시그널(적색/녹색 영역)이 업데이트되며, 대화형 F1-Score가 실시간으로 재계산되어 표시됩니다.\n",
                        "- **바이어스 기간 슬라이더(Bias Window Slider)**를 조절해 바이어스 연산 주간 길이를 조절합니다."
                    ]
                    cell['source'] = new_source
                    break
        with open(orig_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(f"Restored original In-sample notebook title at: {orig_path}")
        
    restore_orig_title(gold_orig, 'GOLD')
    restore_orig_title(usdkrw_orig, 'USDKRW')

if __name__ == "__main__":
    clone_and_restore_notebooks()
