import re
import os
import subprocess

def create_and_run(base_script, target_script, filename, outname, start_date, repeat=50):
    with open(base_script, 'r') as f:
        content = f.read()
    
    # Replace FILENAME
    content = re.sub(r"FILENAME\s*=\s*['\"].*?['\"]", f"FILENAME = '{filename}'", content)
    # Replace START_DATE
    content = re.sub(r"START_DATE\s*=\s*['\"].*?['\"]", f"START_DATE = '{start_date}'", content)
    # Replace REPEAT
    content = re.sub(r"REPEAT\s*=\s*\d+", f"REPEAT = {repeat}", content)
    # Replace out_filename assignment
    content = re.sub(r"out_filename\s*=\s*['\"].*?['\"]", f"out_filename = '{outname}'", content)
    
    # Replace column name 'SP500_M1980_F6' with proper name e.g., '10YUSB_M1980_F6'
    col_name = outname.split('/')[-1].replace('.csv', '')
    content = content.replace("'SP500_M1980_F6'", f"'{col_name}'")
    
    # Replace print prefix
    content = content.replace("[M1980_F6]", f"[{col_name}]")
    
    with open(target_script, 'w') as f:
        f.write(content)
    print(f"--- Running {target_script} ---")
    
    # Run the script
    process = subprocess.Popen(["python", target_script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in iter(process.stdout.readline, ''):
        print(line.strip())
    process.wait()
    print(f"--- Finished {target_script} ---")

if __name__ == '__main__':
    # 1. 10YUSB M1980
    create_and_run(
        'fast_M1980_F6.py',
        'scratch/fast_10YUSB_1980_F6.py',
        'datasets/10yusy_b_d_1980.csv',
        'output/10YUSB_M1980_F6.csv',
        '1995-01-01',
        repeat=50
    )
    
    # 2. 10YUSB M2000
    create_and_run(
        'fast_M1980_F6.py',
        'scratch/fast_10YUSB_2000_F6.py',
        'datasets/10yusy_b_d_2000.csv',
        'output/10YUSB_M2000_F6.csv',
        '2007-01-01',
        repeat=50
    )
    print("\nAll F6 processing complete.")
