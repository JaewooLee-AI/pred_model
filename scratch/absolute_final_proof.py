import os
import subprocess

def run_verify(script_path, name, date):
    with open(script_path, 'r') as f:
        code = f.read()
    
    # Replace dates to run only the target date
    code = code.replace("START_DATE = '2026-02-13'", f"START_DATE = '{date}'")
    code = code.replace("END_DATE = '2026-06-18'", f"END_DATE = '{date}'")
    
    temp_path = f"/Users/jwlee/project/pred_model/scratch/temp_{name}_proof.py"
    with open(temp_path, 'w') as f:
        f.write(code)
        
    print(f"\nRunning temporary {name} on CPU for T_DATE {date}...")
    res = subprocess.run(
        ["python", temp_path],
        cwd="/Users/jwlee/models/runs",
        capture_output=True,
        text=True,
        env={**os.environ, "ALLOW_MPS_CHILD": "0"}
    )
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)

run_verify("/Users/jwlee/models/runs/M1980_F24.py", "M1980_F24", "2025-03-07")
