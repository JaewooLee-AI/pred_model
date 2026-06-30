import os
import shutil
import glob

BASE_DIR = '/Users/jwlee/project/pred_model'

ASSETS = ['SP500', 'NASDAQ', 'KOSPI', 'DX', 'USDKRW', 'USDJPY', '10YUSB', 'GOLD', 'USDEUR', 'WTI']

def make_dirs():
    dirs = [
        'data/raw',
        'data/rebuilt',
        'archive/legacy_scripts',
        'pipeline',
        'total'
    ]
    for d in dirs:
        p = os.path.join(BASE_DIR, d)
        if not os.path.exists(p):
            os.makedirs(p)
            print(f"Created directory: {p}")

def move_asset_files():
    for asset in ASSETS:
        asset_dir = os.path.join(BASE_DIR, asset)
        if not os.path.exists(asset_dir):
            continue
            
        print(f"\nProcessing asset: {asset}")
        
        # 1. Move V16_Strict_OOS to pipeline/<asset>
        v16_dir = os.path.join(asset_dir, 'V16_Strict_OOS')
        dest_pipeline = os.path.join(BASE_DIR, 'pipeline', asset.lower())
        if os.path.exists(v16_dir):
            if os.path.exists(dest_pipeline):
                shutil.rmtree(dest_pipeline)
            shutil.move(v16_dir, dest_pipeline)
            print(f"Moved {v16_dir} -> {dest_pipeline}")
            
        # 2. Create archive/<asset>
        dest_archive = os.path.join(BASE_DIR, 'archive', asset.lower())
        os.makedirs(dest_archive, exist_ok=True)
        
        # 3. Move other V* folders and files to archive/<asset>
        for item in os.listdir(asset_dir):
            item_path = os.path.join(asset_dir, item)
            # Skip V16_Strict_OOS (already moved)
            if item == 'V16_Strict_OOS':
                continue
            # Move V* directories
            if os.path.isdir(item_path) and item.startswith('V'):
                dest_path = os.path.join(dest_archive, item)
                if os.path.exists(dest_path):
                    if os.path.isdir(dest_path):
                        shutil.rmtree(dest_path)
                    else:
                        os.remove(dest_path)
                shutil.move(item_path, dest_path)
                print(f"Moved directory {item_path} -> {dest_path}")
            # Move non-directory files like pdf, rtf, csv to archive except SP500_PRED.csv
            elif os.path.isfile(item_path):
                if item == 'SP500_PRED.csv':
                    dest_pred = os.path.join(BASE_DIR, 'data/rebuilt/SP500_PRED.csv')
                    shutil.move(item_path, dest_pred)
                    print(f"Moved {item_path} -> {dest_pred}")
                elif item != '.DS_Store':
                    dest_path = os.path.join(dest_archive, item)
                    shutil.move(item_path, dest_path)
                    print(f"Moved file {item_path} -> {dest_path}")

def move_global_data():
    # Move V3/datasets/*.csv to data/raw/
    v3_datasets_dir = os.path.join(BASE_DIR, 'V3/datasets')
    if os.path.exists(v3_datasets_dir):
        for f in glob.glob(os.path.join(v3_datasets_dir, '*.csv')):
            dest = os.path.join(BASE_DIR, 'data/raw', os.path.basename(f))
            shutil.move(f, dest)
            print(f"Moved raw data {f} -> {dest}")
            
    # Move V3/models/*.csv to data/rebuilt/
    v3_models_dir = os.path.join(BASE_DIR, 'V3/models')
    if os.path.exists(v3_models_dir):
        for f in glob.glob(os.path.join(v3_models_dir, '*.csv')):
            dest = os.path.join(BASE_DIR, 'data/rebuilt', os.path.basename(f))
            shutil.move(f, dest)
            print(f"Moved rebuilt data {f} -> {dest}")
            
    # Move output/*.csv to data/rebuilt/
    output_dir = os.path.join(BASE_DIR, 'output')
    if os.path.exists(output_dir):
        for f in glob.glob(os.path.join(output_dir, '*.csv')):
            dest = os.path.join(BASE_DIR, 'data/rebuilt', os.path.basename(f))
            shutil.move(f, dest)
            print(f"Moved output data {f} -> {dest}")
            
    # Move docs/*.csv to data/rebuilt/ or raw/
    docs_dir = os.path.join(BASE_DIR, 'docs')
    if os.path.exists(docs_dir):
        for f in glob.glob(os.path.join(docs_dir, '*.csv')):
            # Daily raw dataset in docs
            if '^spx' in f:
                dest = os.path.join(BASE_DIR, 'data/raw', os.path.basename(f))
            else:
                dest = os.path.join(BASE_DIR, 'data/rebuilt', os.path.basename(f))
            shutil.move(f, dest)
            print(f"Moved docs data {f} -> {dest}")

def move_total_to_lowercase():
    total_uppercase = os.path.join(BASE_DIR, 'TOTAL')
    total_lowercase = os.path.join(BASE_DIR, 'total')
    if os.path.exists(total_uppercase) and total_uppercase != total_lowercase:
        # Check if total_lowercase already exists
        if os.path.exists(total_lowercase):
            # Merge contents or remove
            shutil.rmtree(total_lowercase)
        shutil.move(total_uppercase, total_lowercase)
        print(f"Renamed TOTAL -> total")

def move_legacy_scripts():
    scripts = [
        'aggregate_10_assets.py',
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
    # Move V3 folder to archive/v3
    v3_dir = os.path.join(BASE_DIR, 'V3')
    dest_v3 = os.path.join(BASE_DIR, 'archive/v3')
    if os.path.exists(v3_dir):
        if os.path.exists(dest_v3):
            shutil.rmtree(dest_v3)
        shutil.move(v3_dir, dest_v3)
        print(f"Moved V3 to archive/v3")
        
    # Move output folder to archive/output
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
            # Check if empty (excluding hidden files)
            files = [f for f in os.listdir(asset_dir) if f != '.DS_Store']
            if not files:
                shutil.rmtree(asset_dir)
                print(f"Removed empty asset folder: {asset_dir}")

def main():
    make_dirs()
    move_asset_files()
    move_global_data()
    move_total_to_lowercase()
    move_legacy_scripts()
    clean_empty_dirs()
    print("\nReorganization script executed successfully.")

if __name__ == '__main__':
    main()
