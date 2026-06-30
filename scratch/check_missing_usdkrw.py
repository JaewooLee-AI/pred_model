import os
import pandas as pd

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    # Find all USDKRW csv files to make sure we use the correct one
    possible_paths = [
        os.path.join(base_dir, "archive", "v3", "models", "분석용", "USDKRW.csv"),
        os.path.join(base_dir, "data", "rebuilt", "USDKRW.csv")
    ]
    
    found = False
    for path in possible_paths:
        if os.path.exists(path):
            print(f"[FOUND] Target file at: {path}")
            df = pd.read_csv(path)
            print(f"Total Rows: {len(df)}")
            print("Columns in file:", list(df.columns))
            
            # Check missing close
            close_col = [c for c in df.columns if 'close' in c.lower() or 'price' in c.lower()]
            if close_col:
                c_name = close_col[0]
                missing_count = df[c_name].isna().sum()
                print(f"Missing values in '{c_name}': {missing_count} rows")
                if missing_count > 0:
                    missing_df = df[df[c_name].isna()]
                    print("\nFirst 10 missing rows:")
                    print(missing_df.head(10))
                    print("\nLast 10 missing rows:")
                    print(missing_df.tail(10))
            found = True
            break
            
    if not found:
        print("[ERROR] No USDKRW.csv files found in the project directory.")

if __name__ == "__main__":
    main()
