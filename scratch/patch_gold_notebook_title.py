import json

def patch_title():
    notebook_path = "/Users/jwlee/project/pred_model/pipeline/gold/GOLD_Consensus_Interactive_Viewer.ipynb"
    
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    # Find the first markdown cell and update its title
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'markdown':
            source = cell.get('source', [])
            if any('# GOLD' in line or 'Consensus' in line for line in source):
                new_source = [
                    "# GOLD Strict Out-of-Sample (Walk-forward) 대화형 분석 뷰어\n",
                    "\n",
                    "본 쥬피터 노트북은 실제 종가 정보가 사후적으로 개입되는 편향(Look-ahead Bias)을 100% 차단하기 위해, 각 시점($t$)에서 오직 과거 데이터만으로 모델을 학습시키고 다음 1주($t+1$)를 순고하게 예측하여 기록한 **엄격한 시간 순차적(Walk-forward) OOS 백테스팅** 결과를 시각화합니다.\n",
                    "\n",
                    "- **연도 슬라이더(Year Range Slider)**를 조절해 역사적 특정 구간(예: 2020 코로나 사태, 2024 골드 폭등기 등)을 돋보기처럼 확대하여 검증할 수 있습니다.\n",
                    "- **임계값 슬라이더(Meta Threshold Slider)**를 변경함에 따라 실시간으로 매매 시그널(적색/녹색 영역)이 업데이트되며, 해당 범위 내의 **역사적 OOS F1-Score가 실시간으로 재계산**되어 표시됩니다.\n",
                    "- **KAMA 라인 드롭다운**을 통해 Kaufman Adaptive Moving Average 선의 시각화 여부를 토글할 수 있습니다.\n",
                    "- **바이어스 기간 슬라이더(Bias Window Slider)**를 조절해 에너지 바이어스 및 빈도 바이어스의 연산 주간 길이를 조절합니다."
                ]
                cell['source'] = new_source
                break
                
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("Successfully patched GOLD notebook title cell to reflect Strict OOS.")

if __name__ == "__main__":
    patch_title()
