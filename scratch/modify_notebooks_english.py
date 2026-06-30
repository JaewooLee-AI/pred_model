import json
import os

def translate_notebook(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return
        
    with open(file_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    replacements = {
        "조회 연도:": "Year Range:",
        "KAMA 10선:": "KAMA 10 Line:",
        "진입 임계값:": "Entry Threshold:",
        "바이어스 윈도우 (주):": "Bias Window (weeks):",
        "선택한 구간에 데이터가 존재하지 않습니다.": "No data available for the selected range.",
        "상승 (Bull)": "Up (Bull)",
        "하락 (Bear)": "Down (Bear)",
        "상승 신뢰지수 (Directional Prob)": "Directional Probability",
        "Directional Prob (상승확률):": "Directional Prob (Bullish):",
        "Raw Meta Prob (원신뢰도):": "Raw Meta Prob (Confidence):",
        "Direction (예측방향):": "Direction (Predicted):",
        "상승 에너지 바이어스 (Bullish)": "Bullish Energy Bias",
        "하락 에너지 바이어스 (Bearish)": "Bearish Energy Bias",
        "방향 일관성 (Freq Bias)": "Frequency Bias",
        "KOSPI 합의(Consensus) 모델 역사적 구간 분석": "KOSPI Consensus Model Historical Analysis",
        "S&P 500 합의(Consensus) 모델 역사적 구간 분석": "S&P 500 Consensus Model Historical Analysis",
        "구간 F1-Score:": "Interval F1-Score:",
        "임계값:": "Threshold:",
        "윈도우:": "Window:",
        "주)": "weeks)",
        "성공적으로 KOSPI 합의 모델 데이터를 로드했습니다. 데이터 길이:": "Successfully loaded KOSPI consensus data. Data length:",
        "성공적으로 S&P 500 합의 모델 데이터를 로드했습니다. 데이터 길이:": "Successfully loaded S&P 500 consensus data. Data length:",
        "데이터 로드 실패": "Failed to load data",
        "데이터 길이:": "Data length:",
        "KOSPI Close": "KOSPI Close",
        "SP500 Close": "S&P 500 Close",
        "Consensus Predict": "Consensus Predict",
        "KAMA 10": "KAMA 10"
    }
    
    modified = False
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code' or cell.get('cell_type') == 'markdown':
            source = cell.get('source', [])
            source_str = "".join(source)
            
            temp_str = source_str
            for ko_txt, en_txt in replacements.items():
                if ko_txt in temp_str:
                    temp_str = temp_str.replace(ko_txt, en_txt)
                    
            if temp_str != source_str:
                # Split back into lines
                new_source = []
                lines = temp_str.split('\n')
                for i, line in enumerate(lines):
                    if i < len(lines) - 1:
                        new_source.append(line + '\n')
                    else:
                        new_source.append(line)
                cell['source'] = new_source
                modified = True
                
    if modified:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print(f"Successfully translated and saved {os.path.basename(file_path)}")
    else:
        print(f"No translation modifications were needed for {os.path.basename(file_path)}")

if __name__ == "__main__":
    kospi_viewer = "/Users/jwlee/project/pred_model/pipeline/kospi/KOSPI_Consensus_Interactive_Viewer.ipynb"
    sp500_viewer = "/Users/jwlee/project/pred_model/pipeline/sp500/SP500_Consensus_Interactive_Viewer.ipynb"
    
    translate_notebook(kospi_viewer)
    translate_notebook(sp500_viewer)
