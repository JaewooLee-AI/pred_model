import os
import re

base_dir = '/Users/jwlee/project/pred_model/SP500/V7_No_F6/runs'

# 1. Patch 1_sp500_v5_features.py
f1 = os.path.join(base_dir, '1_sp500_v5_features.py')
with open(f1, 'r') as f: content = f.read()

content = re.sub(r"'SP500_M1980_F6',\s*", "", content)
content = re.sub(r"'SP500_M2000_F6',\s*", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6'", "", content)
content = re.sub(r"df\['Spread_A_F24_F6'\].*?\n", "", content)
content = re.sub(r"df\['Spread_A_F12_F6'\].*?\n", "    df['Spread_A_F24_F12'] = df['SP500_M1980_F24_Frac'] - df['SP500_M1980_F12_Frac']\n", content)
content = re.sub(r"df\['Spread_B_F24_F6'\].*?\n", "", content)
content = re.sub(r"df\['Spread_B_F12_F6'\].*?\n", "    df['Spread_B_F24_F12'] = df['SP500_M2000_F24_Frac'] - df['SP500_M2000_F12_Frac']\n", content)
content = re.sub(r"df\['Model_Spread_F6'\].*?\n", "", content)
content = re.sub(r"base_for_rolling = \[.*?\]", "base_for_rolling = ['SP500_M1980_F12_Frac', 'SP500_M2000_F12_Frac']", content)
content = re.sub(r"SP500_M1980_VOL4_F6_Frac", "SP500_M1980_F12_Frac", content)
content = re.sub(r"'Spread_A_F24_F6', 'Spread_A_F12_F6',", "'Spread_A_F24_F12',", content)
content = re.sub(r"'Spread_B_F24_F6', 'Spread_B_F12_F6',", "'Spread_B_F24_F12',", content)
content = re.sub(r"'Model_Spread_F6', ", "", content)

with open(f1, 'w') as f: f.write(content)

# 2. Patch 2_sp500_v5_shap_pruning.py
f2 = os.path.join(base_dir, '2_sp500_v5_shap_pruning.py')
with open(f2, 'r') as f: content = f.read()

content = re.sub(r"'SP500_M1980_F6_Frac', ", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6_Frac', ", "", content)
content = re.sub(r"'Spread_A_F24_F6', 'Spread_A_F12_F6',", "'Spread_A_F24_F12',", content)
content = re.sub(r"'SP500_M1980_F6_Frac_std_.*?_roc_10',", "", content)
content = re.sub(r"c\.startswith\('SP500_M1980_F6'\) or ", "", content)
content = re.sub(r"c\.startswith\('SP500_M1980_VOL4_F6'\) or ", "", content)

content = re.sub(r"'SP500_M2000_F6_Frac', ", "", content)
content = re.sub(r"'Spread_B_F24_F6', 'Spread_B_F12_F6',", "'Spread_B_F24_F12',", content)
content = re.sub(r"'Model_Spread_F6', ", "", content)
content = re.sub(r"c\.startswith\('SP500_M2000_F6'\) or ", "", content)

with open(f2, 'w') as f: f.write(content)

# 3. Patch 3_sp500_v5_meta_ensemble.py
f3 = os.path.join(base_dir, '3_sp500_v5_meta_ensemble.py')
with open(f3, 'r') as f: content = f.read()

content = re.sub(r"'SP500_M1980_F6_Frac', ", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6_Frac', ", "", content)
content = re.sub(r"'Spread_A_F24_F6', 'Spread_A_F12_F6',", "'Spread_A_F24_F12',", content)
content = re.sub(r"c\.startswith\('SP500_M1980_F6'\) or ", "", content)
content = re.sub(r"c\.startswith\('SP500_M1980_VOL4_F6'\) or ", "", content)

content = re.sub(r"'SP500_M2000_F6_Frac', ", "", content)
content = re.sub(r"'Spread_B_F24_F6', 'Spread_B_F12_F6',", "'Spread_B_F24_F12',", content)
content = re.sub(r"'Model_Spread_F6', ", "", content)
content = re.sub(r"c\.startswith\('SP500_M2000_F6'\) or ", "", content)

with open(f3, 'w') as f: f.write(content)

# 4. Patch 5_sp500_v6_super_ensemble.py
f5 = os.path.join(base_dir, '5_sp500_v6_super_ensemble.py')
with open(f5, 'r') as f: content = f.read()

# Replace Vol_Z_Score logic which relies on VOL4_F6
content = re.sub(r"df\['Vol_Z_Score'\] = \(df\['SP500_M1980_VOL4_F6_Frac'\].*?\n", "    df['Vol_Z_Score'] = (df['SP500_M1980_F12_Frac'] - df['SP500_M1980_F12_Frac'].rolling(26).mean()) / (df['SP500_M1980_F12_Frac'].rolling(26).std() + 1e-5)\n", content)

with open(f5, 'w') as f: f.write(content)

print("Patching complete.")
