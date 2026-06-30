import os

def clone_notebook():
    src_path = "/Users/jwlee/project/pred_model/pipeline/kospi/KOSPI_Consensus_Interactive_Viewer.ipynb"
    dest_path = "/Users/jwlee/project/pred_model/pipeline/usdkrw/USDKRW_Consensus_Interactive_Viewer.ipynb"
    
    if not os.path.exists(src_path):
        print(f"Source KOSPI notebook not found at {src_path}")
        return
        
    with open(src_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # Perform global replacements to adapt KOSPI content to USDKRW
    replacements = {
        "KOSPI_Consensus_Interactive_Viewer": "USDKRW_Consensus_Interactive_Viewer",
        "KOSPI Consensus Model Historical Analysis": "USDKRW Consensus Model Historical Analysis",
        "KOSPI Close": "USDKRW Close",
        "KOSPI_Close": "USDKRW_Close",
        "KOSPI_M1980_F12": "USDKRW_M1980_F12",
        "KOSPI_M1980_F24": "USDKRW_M1980_F24",
        "KOSPI_M2000_F12": "USDKRW_M2000_F12",
        "KOSPI_M2000_F24": "USDKRW_M2000_F24",
        "KOSPI Index Price": "Exchange Rate (USDKRW)",
        "kospi_consensus_final.csv": "usdkrw_consensus_final.csv",
        "Successfully loaded KOSPI consensus data.": "Successfully loaded USDKRW consensus data.",
        "KOSPI": "USDKRW",
        "default_threshold = 0.43": "default_threshold = 0.40",
        "default_threshold=0.43": "default_threshold=0.40"
    }
    
    for ko_text, en_text in replacements.items():
        content = content.replace(ko_text, en_text)
        
    with open(dest_path, 'w', encoding='utf-8') as f:
        f.write(content)
        
    print(f"Successfully cloned and translated KOSPI notebook into {dest_path}")

if __name__ == "__main__":
    clone_notebook()
