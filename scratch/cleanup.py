import os
import shutil

BASE_DIR = '/Users/jwlee/project/pred_model'
ASSETS = ['SP500', 'NASDAQ', 'KOSPI', 'DX', 'USDKRW', 'USDJPY', '10YUSB', 'GOLD', 'USDEUR', 'WTI']

def move_legacy_scripts():
    scripts = [
        'aggregate_10_assets.py',
        'aggregate_v16_assets.py',
        'find_sp500_similar_past.py',
        'fix_indentation.py',
        'kama_divergence_analysis.py',
        'patch_meta_prob_hover.py',
        'patch_meta_prob_trace.py',
        'weekly_plan.rtf',
        'test.html'
    ]
    for s in scripts:
        src = os.path.join(BASE_DIR, s)
        if os.path.exists(src):
            dest = os.path.join(BASE_DIR, 'archive/legacy_scripts', s)
            shutil.move(src, dest)
            print(f"Moved legacy script {src} -> {dest}")
            
    # Move generate_v16_viewers.py to pipeline/
    gen_viewers = os.path.join(BASE_DIR, 'generate_v16_viewers.py')
    if os.path.exists(gen_viewers):
        dest = os.path.join(BASE_DIR, 'pipeline/generate_v16_viewers.py')
        shutil.move(gen_viewers, dest)
        print(f"Moved generate_v16_viewers.py -> {dest}")

def clean_empty_dirs():
    # Move V3 folder to archive/v3 if it exists and clean
    v3_dir = os.path.join(BASE_DIR, 'V3')
    dest_v3 = os.path.join(BASE_DIR, 'archive/v3')
    if os.path.exists(v3_dir):
        if os.path.exists(dest_v3):
            shutil.rmtree(dest_v3)
        shutil.move(v3_dir, dest_v3)
        print(f"Moved V3 to archive/v3")
        
    # Move output folder to archive/output if it exists and clean
    out_dir = os.path.join(BASE_DIR, 'output')
    dest_out = os.path.join(BASE_DIR, 'archive/output')
    if os.path.exists(out_dir):
        if os.path.exists(dest_out):
            shutil.rmtree(dest_out)
        shutil.move(out_dir, dest_out)
        print(f"Moved output to archive/output")
        
    # Remove empty asset folders
    for asset in ASSETS:
        asset_dir = os.path.join(BASE_DIR, asset)
        if os.path.exists(asset_dir):
            files = [f for f in os.listdir(asset_dir) if f != '.DS_Store']
            if not files:
                shutil.rmtree(asset_dir)
                print(f"Removed empty asset folder: {asset_dir}")
            else:
                # If there are remaining files, move them to archive/<asset>/
                dest_archive = os.path.join(BASE_DIR, 'archive', asset.lower())
                os.makedirs(dest_archive, exist_ok=True)
                for f in files:
                    src_f = os.path.join(asset_dir, f)
                    dest_f = os.path.join(dest_archive, f)
                    shutil.move(src_f, dest_f)
                    print(f"Moved leftover {src_f} -> {dest_f}")
                shutil.rmtree(asset_dir)
                print(f"Removed asset folder: {asset_dir}")

def main():
    move_legacy_scripts()
    clean_empty_dirs()
    print("\nCleanup script executed successfully.")

if __name__ == '__main__':
    main()
