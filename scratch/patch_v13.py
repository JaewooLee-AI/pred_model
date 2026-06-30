import os
import re

base_dir = '/Users/jwlee/project/pred_model/SP500/V13_No_F6'

# 1_sp500_v12_backcasting.py
f1 = os.path.join(base_dir, '1_sp500_v12_backcasting.py')
with open(f1, 'r') as f: content = f.read()
content = re.sub(r"'SP500_M1980_F6',\s*", "", content)
content = re.sub(r"'SP500_M1980_VOL4_F6',\s*", "", content)
content = re.sub(r"'SP500_M2000_F6',\s*", "", content)
with open(f1, 'w') as f: f.write(content)

# 2_sp500_v12_features.py
f2 = os.path.join(base_dir, '2_sp500_v12_features.py')
with open(f2, 'r') as f: content = f.read()
content = re.sub(r"df\['Spread_M1980_F12_F6'\].*?\n", "", content)
content = re.sub(r"df\['Spread_M2000_F12_F6'\].*?\n", "", content)
content = re.sub(r"df\['Vol_Ratio_F6'\].*?\n", "", content)
with open(f2, 'w') as f: f.write(content)

# 4_sp500_v12_primary_model.py
f4 = os.path.join(base_dir, '4_sp500_v12_primary_model.py')
with open(f4, 'r') as f: content = f.read()
content = re.sub(r"'SP500_M1980_F6', 'SP500_M1980_VOL4_F6',", "", content)
content = re.sub(r"'SP500_M2000_F6',", "", content)
content = re.sub(r"'Spread_M1980_F12_F6', ", "", content)
content = re.sub(r"'Spread_M2000_F12_F6', ", "", content)
content = re.sub(r"'Vol_Ratio_F6', ", "", content)
with open(f4, 'w') as f: f.write(content)

# 5_sp500_v12_meta_model.py
f5 = os.path.join(base_dir, '5_sp500_v12_meta_model.py')
with open(f5, 'r') as f: content = f.read()
content = re.sub(r"'SP500_M1980_F6', 'SP500_M1980_VOL4_F6',", "", content)
content = re.sub(r"'SP500_M2000_F6',", "", content)
content = re.sub(r"'Spread_M1980_F12_F6', ", "", content)
content = re.sub(r"'Spread_M2000_F12_F6', ", "", content)
content = re.sub(r"'Vol_Ratio_F6', ", "", content)
with open(f5, 'w') as f: f.write(content)

# generate_sp500_v12_notebook.py
f6 = os.path.join(base_dir, 'generate_sp500_v12_notebook.py')
with open(f6, 'r') as f: content = f.read()
content = content.replace("SP500_V12", "SP500_V13_Pure_F12_F24")
with open(f6, 'w') as f: f.write(content)

# plot_chart.py
f7 = os.path.join(base_dir, 'plot_chart.py')
if os.path.exists(f7):
    with open(f7, 'r') as f: content = f.read()
    content = content.replace("SP500_V12_Final_Chart.png", "SP500_V13_Pure_F12_F24.png")
    with open(f7, 'w') as f: f.write(content)

print("V13 No F6 patching complete.")
