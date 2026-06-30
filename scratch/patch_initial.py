import os
import re

base_dir = '/Users/jwlee/project/pred_model/SP500/V7_No_F6/runs'

f1 = os.path.join(base_dir, 'generate_initial_v5.py')
with open(f1, 'r') as f: content = f.read()

content = re.sub(r"'SP500_M1980_F6',\s*", "", content)
content = re.sub(r"'SP500_M2000_F6',\s*", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6'", "", content)

content = re.sub(r"df\['Spread_A_F24_F6'\].*?\n", "", content)
content = re.sub(r"df\['Spread_A_F12_F6'\].*?\n", "    df['Spread_A_F24_F12'] = df['SP500_M1980_F24_Frac'] - df['SP500_M1980_F12_Frac']\n", content)
content = re.sub(r"df\['Spread_B_F24_F6'\].*?\n", "", content)
content = re.sub(r"df\['Spread_B_F12_F6'\].*?\n", "    df['Spread_B_F24_F12'] = df['SP500_M2000_F24_Frac'] - df['SP500_M2000_F12_Frac']\n", content)
content = re.sub(r"df\['Model_Spread_F6'\].*?\n", "", content)

content = re.sub(r"'SP500_M1980_F6_Frac', ", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6_Frac', ", "", content)
content = re.sub(r"'Spread_A_F24_F6', 'Spread_A_F12_F6'", "'Spread_A_F24_F12'", content)

content = re.sub(r"'SP500_M2000_F6_Frac', ", "", content)
content = re.sub(r"'Spread_B_F24_F6', 'Spread_B_F12_F6', 'Model_Spread_F6', ", "'Spread_B_F24_F12', ", content)

with open(f1, 'w') as f: f.write(content)

print("Patching initial complete.")
