import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def analyze_f6_impact(asset_name):
    filepath = f'/Users/jwlee/project/pred_model/V3/models/{asset_name}.csv'
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    
    close_col = f'{asset_name}_Close'
    f6_col = f'{asset_name}_M1980_F6'
    f12_col = f'{asset_name}_M1980_F12'
    f24_col = f'{asset_name}_M1980_F24'
    
    # 4주(약 1달) 뒤 미래 상승 여부 타겟 생성
    df['Target_4w'] = df[close_col].shift(-4) > df[close_col]
    
    # 초단기(F6) 스코어와 초단기 주가 변화(4주) 간의 상관계수
    df['Past_4w_Return'] = df[close_col].pct_change(4)
    corr_f6 = df['Past_4w_Return'].corr(df[f6_col])
    
    df_clean = df.dropna(subset=[f6_col, f12_col, f24_col, 'Target_4w']).copy()
    
    X = df_clean[[f6_col, f12_col, f24_col]]
    y = df_clean['Target_4w'].astype(int)
    
    # 랜덤포레스트로 변수 중요도(Feature Importance) 추출
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    rf.fit(X, y)
    
    importances = rf.feature_importances_
    
    print(f'\\n========== {asset_name} ==========')
    print(f'1. 과거 4주 단기수익률 vs F6 상관계수: {corr_f6:.4f}')
    print(f'2. 미래 한달 방향성 예측 기여도 (Feature Importance):')
    print(f'   - [초단기] F6 기여도 : {importances[0]*100:.1f}%')
    print(f'   - [단기]   F12 기여도: {importances[1]*100:.1f}%')
    print(f'   - [중장기] F24 기여도: {importances[2]*100:.1f}%')

analyze_f6_impact('SP500')
analyze_f6_impact('USDKRW')
