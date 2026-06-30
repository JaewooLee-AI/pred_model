import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_auc_score

def test_single_feature_auc():
    filepath = 'output/SP500.csv'
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return
        
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df = df.sort_index()
    
    close_col = 'SP500_Close'
    df[close_col] = df[close_col].ffill()
    
    # Define Targets
    df['Target_F6'] = (df[close_col].shift(-6) > df[close_col]).astype(int)
    df['Target_F50'] = (df[close_col].shift(-50) > df[close_col]).astype(int)
    
    # 1. Base Features (Existing)
    features_base = {}
    if 'SP500_M1980_F6' in df.columns: features_base['Base_1980_F6'] = df['SP500_M1980_F6']
    if 'SP500_M1980_F12' in df.columns: features_base['Base_1980_F12'] = df['SP500_M1980_F12']
    if 'SP500_M1980_F24' in df.columns: features_base['Base_1980_F24'] = df['SP500_M1980_F24']
    if 'SP500_M2000_F24' in df.columns: features_base['Base_2000_F24'] = df['SP500_M2000_F24']
    
    if 'Base_1980_F6' in features_base and 'Base_1980_F12' in features_base:
        features_base['Base_Combo'] = features_base['Base_1980_F6']*0.8 + features_base['Base_1980_F12']*0.2
        
    # 2. Volatility Features (New)
    features_vol = {}
    if 'SP500_VOL4_M1980_F6' in df.columns: features_vol['VOL4_1980_F6'] = df['SP500_VOL4_M1980_F6']
    if 'SP500_VOL4_M2000_F6' in df.columns: features_vol['VOL4_2000_F6'] = df['SP500_VOL4_M2000_F6']
    
    if 'VOL4_1980_F6' in features_vol and 'VOL4_2000_F6' in features_vol:
        features_vol['VOL4_Combo'] = (features_vol['VOL4_1980_F6'] + features_vol['VOL4_2000_F6']) / 2.0
        
    all_features = {**features_base, **features_vol}
    
    # Filter eval period: 2020-01-01 to Present
    eval_df = df.loc['2020-01-01':].copy()
    
    results = []
    
    for target_name in ['Target_F6', 'Target_F50']:
        for f_name, f_series in all_features.items():
            valid = eval_df[[target_name]].copy()
            valid['Score'] = f_series
            valid = valid.dropna()
            
            if len(valid) < 10: continue
            
            y_true = valid[target_name]
            y_score = valid['Score'] / 100.0
            
            auc = roc_auc_score(y_true, y_score)
            is_inverted = False
            
            if roc_auc_score(y_true, 1 - y_score) > auc:
                auc = roc_auc_score(y_true, 1 - y_score)
                is_inverted = True
                
            group = 'Base' if f_name in features_base else 'Volatility'
            
            results.append({
                'Target': target_name,
                'Group': group,
                'Feature': f_name,
                'AUC': auc,
                'Inverted': is_inverted
            })
            
    res_df = pd.DataFrame(results)
    
    print("=====================================================")
    print("   SINGLE FEATURE ROC-AUC ANALYSIS (like Auto_Master)")
    print("=====================================================")
    
    for target in ['Target_F6', 'Target_F50']:
        print(f"\n>>> TARGET: {target} (Predicting {target.split('_')[1]} trend)")
        sub = res_df[res_df['Target'] == target].sort_values(by='AUC', ascending=False)
        for _, row in sub.iterrows():
            inv_str = "(Inverted)" if row['Inverted'] else ""
            print(f"[{row['Group']:<10}] {row['Feature']:<15} : AUC = {row['AUC']:.4f} {inv_str}")
            
    # Plotting for Target_F6
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sub_f6 = res_df[res_df['Target'] == 'Target_F6'].sort_values(by='AUC', ascending=True)
    
    colors = ['cyan' if g == 'Base' else 'lime' for g in sub_f6['Group']]
    bars = ax.barh(sub_f6['Feature'], sub_f6['AUC'], color=colors, alpha=0.8)
    
    ax.axvline(0.5, color='white', linestyle='--', alpha=0.5) # Random guess baseline
    ax.set_xlim(0.4, 0.8)
    ax.set_xlabel('ROC-AUC Score', color='white', fontsize=12)
    ax.set_title('Single Feature ROC-AUC Comparison (Target: 6-Week Forward Trend)', color='white', fontsize=14)
    ax.grid(True, axis='x', alpha=0.2)
    
    # Add labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2.0, f'{width:.4f}', va='center', color='white', fontsize=10)
        
    # Legend
    import matplotlib.patches as mpatches
    cyan_patch = mpatches.Patch(color='cyan', label='Base (Price Trend)')
    lime_patch = mpatches.Patch(color='lime', label='New (Volatility Target)')
    ax.legend(handles=[cyan_patch, lime_patch], loc='lower right')
    
    plt.tight_layout()
    out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/ROC_AUC_SingleFeature_Compare.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nChart saved to: {out_path}")

if __name__ == '__main__':
    test_single_feature_auc()
