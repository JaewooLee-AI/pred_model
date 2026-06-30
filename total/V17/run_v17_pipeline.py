import subprocess
import sys
import os

def run_script(script_name):
    print(f"\n==================================================")
    print(f"   Running: {script_name}...")
    print(f"==================================================")
    result = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR running {script_name}:")
        print(result.stderr)
        sys.exit(1)
    else:
        print(result.stdout)

def main():
    # Make sure we are in the script's directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    scripts = [
        '1_sp500_v17_features.py',
        '2_sp500_v17_hybrid_primary.py',
        '3_sp500_v17_meta_labeling.py',
        '4_create_master_macro_sheet.py',
        '5_train_cross_feedback_model.py',
        '6_evaluate_macro_consistency.py',
        'generate_v17_viewers.py'
    ]
    
    for script in scripts:
        run_script(script)
        
    print("\n🎉 ALL V17 PIPELINE STEPS COMPLETED SUCCESSFULLY!")

if __name__ == '__main__':
    main()
