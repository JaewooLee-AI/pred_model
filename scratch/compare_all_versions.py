import os
import filecmp

run_file = "/Users/jwlee/models/runs/M1980_F24.py"
src_dir = "/Users/jwlee/models/src"

print("=== Comparing runs/M1980_F24.py against models/src/* ===")
for f in sorted(os.listdir(src_dir)):
    if f.endswith(".py"):
        path = os.path.join(src_dir, f)
        try:
            # We compare only the code body, but filecmp.cmp does exact file comparison.
            # Let's read both and check if they have the same content (ignoring comments/whitespace or just doing exact).
            match = filecmp.cmp(run_file, path, shallow=False)
            if match:
                print(f"EXACT MATCH: {f}")
            else:
                # check similarity (e.g. number of identical lines)
                with open(run_file, 'r') as f1, open(path, 'r') as f2:
                    lines1 = f1.readlines()
                    lines2 = f2.readlines()
                if len(lines1) == len(lines2):
                    diff_count = sum(1 for l1, l2 in zip(lines1, lines2) if l1 != l2)
                    print(f"Same line count ({len(lines1)}): {f} | diff lines: {diff_count}")
                else:
                    print(f"Diff size: {f} | runs: {len(lines1)} lines vs src: {len(lines2)} lines")
        except Exception as e:
            print(f"Error comparing {f}: {e}")
