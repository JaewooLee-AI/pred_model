import os
import subprocess

def run_temp(script_path, name):
    with open(script_path, 'r') as f:
        code = f.read()
    
    # Replace dates to run only 2026-02-13
    code = code.replace("START_DATE = '2026-02-13'", "START_DATE = '2026-02-13'")
    code = code.replace("END_DATE = '2026-06-18'", "END_DATE = '2026-02-13'")
    
    temp_path = f"/Users/jwlee/project/pred_model/scratch/temp_{name}.py"
    with open(temp_path, 'w') as f:
        f.write(code)
        
    print(f"\nRunning temporary {name} on CPU...")
    # Run from the runs directory so relative path to dataset resolves correctly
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

run_temp("/Users/jwlee/models/runs/M2000_F12.py", "M2000_F12")
run_temp("/Users/jwlee/models/runs/M2000_F24.py", "M2000_F24")
