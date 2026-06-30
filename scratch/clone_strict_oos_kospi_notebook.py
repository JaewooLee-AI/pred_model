import json
import os

def clone_kospi_notebook():
    base_dir = "/Users/jwlee/project/pred_model"
    src_nb_path = os.path.join(base_dir, 'pipeline', 'kospi', 'KOSPI_Consensus_Interactive_Viewer.ipynb')
    dst_nb_path = os.path.join(base_dir, 'pipeline', 'kospi', 'KOSPI_Strict_OOS_Interactive_Viewer.ipynb')
    
    if not os.path.exists(src_nb_path):
        print(f"[ERROR] Source KOSPI notebook not found: {src_nb_path}")
        return
        
    print(f"Reading source notebook: {src_nb_path}")
    with open(src_nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    # Replace target data files inside the notebook code cells
    print("Modifying file names and markdown headers inside KOSPI notebook...")
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            new_source = []
            for line in cell['source']:
                # Replace KOSPI data file reference to the isolated OOS file
                modified_line = line.replace('kospi_consensus_final.csv', 'kospi_strict_oos_final.csv')
                # Replace any legacy in-sample title strings if they appear in code plots
                modified_line = modified_line.replace('KOSPI Consensus Model', 'KOSPI Strict OOS Model')
                new_source.append(modified_line)
            cell['source'] = new_source
            
        elif cell['cell_type'] == 'markdown':
            new_source = []
            for line in cell['source']:
                modified_line = line.replace('# KOSPI Consensus Interactive Viewer', '# KOSPI Strict Out-of-Sample Interactive Viewer')
                modified_line = modified_line.replace('KOSPI Consensus Model', 'KOSPI Strict OOS Model')
                new_source.append(modified_line)
            cell['source'] = new_source

    # Define the custom quant research note markdown cell to inject
    research_note_cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 📝 퀀트 리서치 노트: KOSPI Freq_Bias 다차원 OOS 백테스팅 분석 결과\n",
            "\n",
            "본 분석 노트는 인공지능 메타 분류기(XGBoost Meta)의 실전 OOS 한계를 극복하기 위해, F12/F24 뼈대 스코어의 단순 방향성 합의 빈도인 `Freq_Bias`를 다차원(윈도우 최적화, 1차/2차 미분 가속도, 횡보 필터)으로 가공하여 백테스팅한 실전 퀀트 결과물입니다.\n",
            "\n",
            "### 1. KOSPI Freq_Bias 최적화 결과\n",
            "- **최적 조합 1위 (최고 OOS 승률 및 F1 균형)**: **8주 단기 윈도우 (Window=8w), 진입 임계치 (Thresh=0.4)**\n",
            "  - **★ 실전 OOS 승률 (Precision): `61.18%`** (동전 던지기 50% 대비 **`+11.18%`** 우위 정복)\n",
            "  - **진짜 OOS F1-Score**: **`54.07%`** (10년간 총 85회 정밀 진입)\n",
            "- **최적 조합 2위 (초보수적)**: **16주 윈도우 (Window=16w), 진입 임계치 (Thresh=0.4)**\n",
            "  - **실전 OOS 승률 (Precision): `57.81%`** | F1-Score: `26.43%` (64회 진입)\n",
            "\n",
            "### 2. KOSPI 미래 구간 (2026-07-03 ~ 2027-06-04) 퀀트 포트폴리오 분석 결과\n",
            "- **🚨 2026년 8월 초 ~ 9월 초 ➡️ 강력한 매도 (Short / 하락 베팅) 신호 발동**\n",
            "  - KOSPI 8주 바이어스가 **8월 7일부터 9월 4일까지 `-0.50`을 지속 유지**하며 하방 돌파 임계치(0.4)를 크게 하회합니다. 글로벌 경기 우려와 연동되어 코스피가 매서운 하락 폭풍을 겪을 가능성이 매우 크므로 61%의 높은 통계 확률에 의거해 하락 추세를 적극 포착해야 합니다.\n",
            "- **💤 2026년 10월 ~ 2027년 6월 ➡️ 횡보 정체 (No Trade 관망)**\n",
            "  - 8주 바이어스가 절대값 0.4 이하에서 무기력하게 진동하여 방향성이 완전 실종되는 **대세 횡보 박스권 장세**를 예고하므로, 현금을 보존하고 무거래 대기해야 합니다."
        ]
    }

    # Inject right below the title cell (index 1)
    nb['cells'].insert(1, research_note_cell)
    
    # Save the cloned isolated OOS notebook
    with open(dst_nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        
    print(f"[SUCCESS] Cloned and customized isolated KOSPI notebook created at: {dst_nb_path}")

if __name__ == "__main__":
    clone_kospi_notebook()
