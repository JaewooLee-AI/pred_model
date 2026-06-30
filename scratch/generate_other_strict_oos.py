import os
import json

def generate_and_patch_all():
    base_dir = "/Users/jwlee/project/pred_model"
    gold_src_script = os.path.join(base_dir, 'pipeline', 'gold', 'train_gold_strict_oos.py')
    
    if not os.path.exists(gold_src_script):
        print("Gold source strict OOS script not found!")
        return
        
    with open(gold_src_script, 'r', encoding='utf-8') as f:
        gold_code = f.read()
        
    assets = {
        'kospi': {
            'name': 'KOSPI',
            'cutoff_date': '2026-06-21',
            'start_date': '2016-01-08'
        },
        'sp500': {
            'name': 'SP500',
            'cutoff_date': '2026-06-21',
            'start_date': '2016-01-08'
        },
        'usdkrw': {
            'name': 'USDKRW',
            'cutoff_date': '2026-06-21',
            'start_date': '2016-01-08'
        }
    }
    
    # 1. Generate OOS scripts for other assets
    for a_key, a_val in assets.items():
        name = a_val['name']
        cutoff = a_val['cutoff_date']
        
        # Localize the code
        code = gold_code.replace('gold', a_key)
        code = code.replace('GOLD', name)
        code = code.replace('2026-06-26', cutoff)
        
        dest_script = os.path.join(base_dir, 'pipeline', a_key, f'train_{a_key}_strict_oos.py')
        with open(dest_script, 'w', encoding='utf-8') as f_dest:
            f_dest.write(code)
        print(f"Generated Strict OOS training engine at: {dest_script}")
        
    # 2. Patch title cells for other Jupyter notebooks
    for a_key, a_val in assets.items():
        name = a_val['name']
        nb_path = os.path.join(base_dir, 'pipeline', a_key, f'{name}_Consensus_Interactive_Viewer.ipynb')
        
        if not os.path.exists(nb_path):
            print(f"Notebook not found at: {nb_path}")
            continue
            
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
            
        # Find the first markdown cell and update its title
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'markdown':
                new_source = [
                    f"# {name} Strict Out-of-Sample (Walk-forward) 대화형 분석 뷰어\n",
                    "\n",
                    f"본 쥬피터 노트북은 실제 종가 정보가 사후적으로 개입되는 편향(Look-ahead Bias)을 100% 차단하기 위해, 각 시점($t$)에서 오직 과거 데이터만으로 모델을 학습시키고 다음 1주($t+1$)를 순고하게 예측하여 기록한 **엄격한 시간 순차적(Walk-forward) OOS 백테스팅** 결과를 시각화합니다.\n",
                    "\n",
                    "- **연도 슬라이더(Year Range Slider)**를 조절해 역사적 특정 구간(예: 2008 금융위기, 2020 코로나 사태 등)을 돋보기처럼 확대하여 검증할 수 있습니다.\n",
                    "- **임계값 슬라이더(Meta Threshold Slider)**를 변경함에 따라 실시간으로 매매 시그널(적색/녹색 영역)이 업데이트되며, 해당 범위 내의 **역사적 OOS F1-Score가 실시간으로 재계산**되어 표시됩니다.\n",
                    "- **KAMA 라인 드롭다운**을 통해 Kaufman Adaptive Moving Average 선의 시각화 여부를 토글할 수 있습니다.\n",
                    "- **바이어스 기간 슬라이더(Bias Window Slider)**를 조절해 에너지 바이어스 및 빈도 바이어스의 연산 주간 길이를 조절합니다."
                ]
                cell['source'] = new_source
                break
                
        with open(nb_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(f"Successfully patched {name} notebook title cell.")

if __name__ == "__main__":
    generate_and_patch_all()
