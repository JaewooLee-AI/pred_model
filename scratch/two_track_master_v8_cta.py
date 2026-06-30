#!/usr/bin/env python
# coding: utf-8
"""
Two-Track Master Analyzer (V8.3 - CTA Trend Follower PERFECT FINAL)
Integrates PCA, HMM, and Vol-Targeting for 0-100% Exposure Management
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import warnings

warnings.filterwarnings('ignore')
plt.style.use('default')

RAW_MAPPING = {
    'SP500': '^spx_d_1980.csv',
    'KOSPI': '^kospi_d_1980.csv',
    'DX': 'dx_d_1980.csv',
    '10YUSB': '10yusy_b_d_1980.csv',
    'WTI': 'wti_d_1980.csv',
    'GOLD': 'xauusd_d_1980.csv',
    'USDJPY': 'usdjpy_d_1980.csv',
    'USDKRW': 'usdkrw_d_1980.csv',
    'NASDAQ': '^ndx_d_1980.csv'
}

def main():
    parser = argparse.ArgumentParser(description="Logic V8.3 CTA Trend Follower")
    parser.add_argument("asset", type=str, help="Asset name")
    parser.add_argument("--start", type=str, default="2024-01-01", help="Plot start")
    parser.add_argument("--end", type=str, default=None, help="Plot end")
    args = parser.parse_args()
    
    asset = args.asset.upper()
    filepath = f"output/{asset}.csv"
    
    print("==================================================================")
    print(f"       {asset} V8.3 CTA TREND FOLLOWER (ALL BUGS FIXED) ")
    print("==================================================================")
    
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        sys.exit(1)
        
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True).sort_index()
    raw_file = RAW_MAPPING.get(asset, f"^{asset.lower()}_d_1980.csv")
    raw_path = f"datasets/{raw_file}"
    if not os.path.exists(raw_path):
        print(f"Error: Raw data {raw_path} not found.")
        sys.exit(1)
        
    raw = pd.read_csv(raw_path, index_col='Date', parse_dates=True).sort_index()
    raw = raw[~raw.index.duplicated(keep='last')]
    raw.index = raw.index.normalize()
    df.index = df.index.normalize()
    
    cols_to_keep = []
    for p in ['1980', '2000']:
        for m in ['F6', 'F12', 'F24', 'VOL4_F6', 'VOL4_F12']:
            c1 = f'{asset}_M{p}_{m}'
            c2 = f'{asset}_VOL4_M{p}_{m.replace("VOL4_", "")}'
            if c1 in df.columns: cols_to_keep.append(c1)
            if c2 in df.columns: cols_to_keep.append(c2)
    if 'AI_Volatility_Score' in df.columns: cols_to_keep.append('AI_Volatility_Score')
    if f'{asset}_VOL_12' in df.columns: cols_to_keep.append(f'{asset}_VOL_12')
            
    ai_data = df[[c for c in cols_to_keep if c in df.columns]].copy()
    
    # 조인되면서 일간(Daily) 데이터프레임으로 변환됨
    combined = raw.join(ai_data, how='outer')
    
    for c in combined.columns:
        if c != 'Target':
            combined[c] = combined[c].ffill().bfill().fillna(0)
            
    # =========================================================================
    # ✅ FIX 1: 정상적인 일간(Daily) 이평선: MA40=약 2개월, MA200=약 10개월
    # =========================================================================
    combined['MA40'] = combined['Close'].rolling(window=40).mean()
    combined['MA200'] = combined['Close'].rolling(window=200).mean()

    # -------------------------------------------------------------
    # HMM Regime Modeling (전체 데이터 자율 학습)
    # -------------------------------------------------------------
    feature_cols = []
    if f'{asset}_M1980_F6' in combined.columns and f'{asset}_M1980_F24' in combined.columns:
        combined['Term_Spread'] = combined[f'{asset}_M1980_F6'] - combined[f'{asset}_M1980_F24']
        feature_cols.append('Term_Spread')
        
    if f'{asset}_M1980_F12' in combined.columns and f'{asset}_M2000_F12' in combined.columns:
        combined['Macro_Divergence'] = combined[f'{asset}_M1980_F12'] - combined[f'{asset}_M2000_F12']
        feature_cols.append('Macro_Divergence')
        
    vol_candidates = [f'{asset}_M1980_VOL4_F6', f'{asset}_VOL4_M1980_F6', 'AI_Volatility_Score', f'{asset}_VOL_12']
    vol_col = None
    for vc in vol_candidates:
        if vc in combined.columns:
            vol_col = vc
            break
            
    if vol_col:
        if isinstance(combined[vol_col], pd.DataFrame):
            combined[vol_col] = combined[vol_col].iloc[:, 0]
        feature_cols.append(vol_col)
        
    if feature_cols:
        X_all = combined[feature_cols].copy().fillna(0)
        X_all_std = (X_all - X_all.mean()) / (X_all.std() + 1e-8)
        
        pca = PCA(n_components=min(2, len(feature_cols)))
        pca_result = pca.fit_transform(X_all_std)
        combined['PC1'] = pca_result[:, 0]
        
        hmm_features = ['PC1', vol_col]
        if 'Macro_Divergence' in combined.columns:
            hmm_features.append('Macro_Divergence')
            
        X_all_smoothed = combined[hmm_features].ewm(span=5).mean().bfill()
        scaler = StandardScaler()
        X_all_scaled = scaler.fit_transform(X_all_smoothed)
        
        np.random.seed(42)
        try:
            # =========================================================================
            # ✅ FIX 2: 강제 고정(transmat) 전면 폐기. AI가 데이터를 보고 스스로 완벽한 국면을 찾게 함!
            # =========================================================================
            hmm_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=2000, random_state=42)
            hmm_model.fit(X_all_scaled)
            probs_all = hmm_model.predict_proba(X_all_scaled)
            
            # VOL(변동성) 점수 추출: 작을수록(0) 극단적 위험, 높을수록(100) 안전
            vol_idx = hmm_features.index(vol_col)
            vol_means = hmm_model.means_[:, vol_idx]
            
            # 오름차순 정렬: 0번(VOL 최저=Crash), 1번(Warn), 2번(VOL 최고=Bull)
            state_order = np.argsort(vol_means) 
            
            combined['Prob_Crash'] = probs_all[:, state_order[0]]
            combined['Prob_Warn']  = probs_all[:, state_order[1]]
            combined['Prob_Bull']  = probs_all[:, state_order[2]]
            
        except Exception as e:
            print("HMM Model failed to converge.", e)
            combined['Prob_Bull'] = 1.0; combined['Prob_Warn'] = 0.0; combined['Prob_Crash'] = 0.0
    else:
        combined['Prob_Bull'] = 1.0; combined['Prob_Warn'] = 0.0; combined['Prob_Crash'] = 0.0
        combined['Term_Spread'] = 0; combined['Macro_Divergence'] = 0

    # -------------------------------------------------------------
    # Plot 구간 자르기
    # -------------------------------------------------------------
    start_date = pd.to_datetime(args.start)
    end_date = pd.to_datetime(args.end) if args.end else combined.index[-1]
    
    pdf = combined[(combined.index >= start_date) & (combined.index <= end_date)].copy()
    last_actual_date = raw['Close'].dropna().index[-1]

    # -------------------------------------------------------------
    # V7.0 Sniper Logic (순수 매크로 발작만 캡처)
    # -------------------------------------------------------------
    f6_col = f'{asset}_M1980_F6'
    f12_col = f'{asset}_M2000_F12'
    
    if f6_col in combined.columns:
        # 일간 데이터에서 4주(1달) 하락 속도 측정 = 20 거래일
        diff_1980 = combined[f6_col].diff(20) 
        cond_crash_1980 = (pdf[f6_col] < 80) & (diff_1980.loc[pdf.index] <= -15)
    else:
        cond_crash_1980 = pd.Series(False, index=pdf.index)
        
    if f12_col in combined.columns:
        diff_2000 = combined[f12_col].diff(20)
        cond_crash_2000 = (pdf[f12_col] < 80) & (diff_2000.loc[pdf.index] <= -15)
    else:
        cond_crash_2000 = pd.Series(False, index=pdf.index)
        
    macro_panic = cond_crash_1980 | cond_crash_2000
    
    # 주가가 MA40을 위로 돌파하면 패닉 해제 (미래 결측치 구간에선 작동 중지)
    bull_rebound = (pdf['Close'] > pdf['MA40'])
    bull_rebound.loc[pdf.index > last_actual_date] = False
    
    # =========================================================================
    # ✅ FIX 3: V7 빔에 섞여 있던 '이평선 붕괴' 조건을 삭제하여 지저분한 가짜 빔 완벽 멸종
    # =========================================================================
    pdf['V7_Red_Beam'] = np.nan
    pdf.loc[bull_rebound, 'V7_Red_Beam'] = 0   # 반등 시 해제
    pdf.loc[macro_panic, 'V7_Red_Beam'] = 1    # 매크로 발작 시 빔 발동 (우선순위 최고)
    pdf['V7_Red_Beam'] = pdf['V7_Red_Beam'].ffill().fillna(0)
    pdf['Red_Beam'] = (pdf['V7_Red_Beam'] == 1)

    # -------------------------------------------------------------
    # 4. CTA 비중 조절 (주가 우선주의 Override)
    # -------------------------------------------------------------
    # =========================================================================
    # ✅ FIX 4: Vol Factor 수식 직관적 교정 (100점 = 1.0)
    # =========================================================================
    vol_series = pdf[vol_col].iloc[:, 0] if isinstance(pdf[vol_col], pd.DataFrame) else pdf[vol_col]
    pdf['Vol_Factor'] = np.clip(vol_series / 100.0, 0.0, 1.0)
    macro_exposure = (pdf['Prob_Bull'] + 0.3 * pdf['Prob_Warn']) * pdf['Vol_Factor'] * 100.0
    target_exp = macro_exposure.copy()
    
    is_actual = (pdf.index <= last_actual_date)
    price_above_ma40 = (pdf['Close'] > pdf['MA40']) & is_actual
    
    # MA200 결측치(NaN) 방어 로직
    ma200_cond = (pdf['Close'] > pdf['MA200']) | pdf['MA200'].isna()
    price_above_ma200 = ma200_cond & is_actual
    
    # [Rule A: 절대 하락 방어] MA40이 깨지면 0% 셧다운
    cond_a = (~price_above_ma40) & is_actual
    target_exp = np.where(cond_a, 0.0, target_exp)
    
    # [Rule B: V자 반등] MA40 돌파, MA200 아래 -> 최소 40% 확보
    cond_b = price_above_ma40 & (~price_above_ma200) & is_actual
    target_exp = np.where(cond_b, np.maximum(target_exp, 40.0), target_exp)
    
    # [Rule C: 대세 상승] 둘 다 돌파 -> 최소 60% 확보
    cond_c = price_above_ma40 & price_above_ma200 & is_actual
    target_exp = np.where(cond_c, np.maximum(target_exp, 60.0), target_exp)
    
    # [Rule D: V7 스나이퍼] 터지면 이평선이고 뭐고 무조건 0% 도망!
    target_exp = np.where(pdf['Red_Beam'] == True, 0.0, target_exp)
    
    pdf['Target_Exposure'] = target_exp
    pdf['Exposure_Pct'] = pdf['Target_Exposure'].ewm(span=3).mean()
    pdf['Exposure_Pct'] = pdf['Exposure_Pct'].rolling(window=3).mean().fillna(0) # 부드러운 스무딩

    # =========================================================
    # PLOTTING
    # =========================================================
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 18), gridspec_kw={'height_ratios': [2.5, 1, 1, 1.5]})
    
    ax1.plot(pdf.index, pdf['Close'], color='black', lw=1.5, label='Price')
    ax1.plot(pdf.index, pdf['MA40'], color='orange', linestyle='--', lw=1.5, label='MA40 (Rebound Filter)')
    ax1.plot(pdf.index, pdf['MA200'], color='blue', linestyle=':', lw=1.5, label='MA200 (Trend Defense)')
    ax1.set_title(f'[{asset}] V8.3 CTA Trend Follower (ALL BUGS FIXED)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 스나이퍼 빔은 이제 차트 전체가 아닌 1번, 4번 패널에만 국소적으로 표시
    for ax in [ax1, ax4]:
        ax.fill_between(pdf.index, 0, 1, where=pdf['Red_Beam'], color='darkred', alpha=0.2, transform=ax.get_xaxis_transform())

    ax2.stackplot(pdf.index, pdf['Prob_Bull']*100, pdf['Prob_Warn']*100, pdf['Prob_Crash']*100,
                  labels=['State 0 (Bull)', 'State 1 (Warning/Divergence)', 'State 2 (Crash/Panic)'],
                  colors=['limegreen', 'gold', 'crimson'], alpha=0.7)
    ax2.set_title('Step 3. HMM Regime Probabilities (0~100%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Probability (%)')
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')

    if feature_cols:
        if 'Term_Spread' in pdf.columns: ax3.plot(pdf.index, pdf['Term_Spread'], color='purple', lw=1.5, label='Term Spread (F6 - F24)')
        if 'Macro_Divergence' in pdf.columns: ax3.plot(pdf.index, pdf['Macro_Divergence'], color='dodgerblue', lw=1.5, label='Macro Divergence (1980 - 2000)')
    ax3.axhline(0, color='black', linestyle='--', lw=1)
    ax3.set_title('Step 1. 3D Macro Scan (Spreads & Divergence)', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)

    ax4.fill_between(pdf.index, 0, pdf['Exposure_Pct'], color='mediumblue', alpha=0.3)
    ax4.plot(pdf.index, pdf['Exposure_Pct'], color='navy', lw=2.5, label='Final CTA Exposure %')
    ax4.axhline(100, color='gray', linestyle='--')
    ax4.axhline(0, color='black', lw=1.5)
    
    override_mask = (pdf['Red_Beam'] == True)
    if override_mask.any():
        ax4.fill_between(pdf.index, 0, 100, where=override_mask, color='darkred', alpha=0.4, label='V7 Override (Sniper Kill-Switch)')
    
    ax4.set_title('Step 4. Final Vol-Targeted Position Exposure (0 ~ 100%)', fontsize=14, fontweight='bold', color='navy')
    ax4.set_ylabel('Exposure %')
    ax4.set_ylim(-10, 110)
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.4)

    plt.tight_layout()
    out_file = f'output/{asset}_V8_CTA_FINAL.png'
    plt.savefig(out_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\n[*] V8.3 CTA Dashboard saved to: {out_file}")

if __name__ == '__main__':
    main()
