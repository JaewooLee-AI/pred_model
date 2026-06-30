import filecmp

files = [
    "/Users/jwlee/project/pred_model/docs/M1980_F24.py",
    "/Users/jwlee/models/runs/M1980_F24.py",
    "/Users/jwlee/project/pred_model-0612-파일정리최종/docs/M1980_F24.py",
    "/Users/jwlee/project/pred_model-0611/docs/M1980_F24.py"
]

print("=== Comparing M1980_F24.py files ===")
for i in range(len(files)):
    for j in range(i+1, len(files)):
        f1, f2 = files[i], files[j]
        try:
            match = filecmp.cmp(f1, f2, shallow=False)
            print(f"Match: {f1.split('/')[-3]} vs {f2.split('/')[-3]}? {match}")
            if not match:
                # print first few lines of difference if we want, or just size
                import os
                print(f"  Sizes: {os.path.getsize(f1)} vs {os.path.getsize(f2)} bytes")
        except Exception as e:
            print(f"Error comparing {f1} and {f2}: {e}")
