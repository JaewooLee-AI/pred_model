import os
import re

BASE_DIR = '/Users/jwlee/project/pred_model'
ASSETS = ['SP500', 'NASDAQ', 'KOSPI', 'DX', 'USDKRW', 'USDJPY', '10YUSB', 'GOLD', 'USDEUR', 'WTI']

def refactor_file(asset):
    asset_lower = asset.lower()
    script_path = os.path.join(BASE_DIR, 'pipeline', asset_lower, f'1_{asset_lower}_v16_backcasting.py')
    if not os.path.exists(script_path):
        print(f"WARNING: Script not found: {script_path}")
        return
        
    with open(script_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # Check if BASE_DIR is already defined in the file
    if 'BASE_DIR = ' not in content:
        # Insert BASE_DIR definition right after import block
        # Find the last import line
        lines = content.split('\n')
        last_import_idx = 0
        for i, line in enumerate(lines):
            if line.startswith('import ') or line.startswith('from '):
                last_import_idx = i
                
        # Insert definition
        lines.insert(last_import_idx + 1, "")
        lines.insert(last_import_idx + 2, "# Dynamic BASE_DIR")
        lines.insert(last_import_idx + 3, 'BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))')
        content = '\n'.join(lines)
        
    # Replace absolute path in read_csv
    pattern = rf"'/Users/jwlee/project/pred_model/output/{asset}\.csv'"
    replacement = f"os.path.join(BASE_DIR, 'data', 'rebuilt', '{asset}.csv')"
    
    new_content, count = re.subn(pattern, replacement, content)
    if count > 0:
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"Successfully refactored paths in {script_path}")
    else:
        # Try with double quotes
        pattern_dq = rf'"/Users/jwlee/project/pred_model/output/{asset}\.csv"'
        new_content, count_dq = re.subn(pattern_dq, replacement, content)
        if count_dq > 0:
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"Successfully refactored paths in {script_path} (double quotes)")
        else:
            print(f"WARNING: Path pattern not found in {script_path}")

def main():
    for asset in ASSETS:
        refactor_file(asset)
    print("\nPath refactoring completed.")

if __name__ == '__main__':
    main()
