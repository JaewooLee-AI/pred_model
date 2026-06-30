import pandas as pd
import numpy as np

# 1. Reconstruct CPU data (from previous turn)
cpu_data = {
    "A": [
        30.80, 38.20, 55.60, 29.30, 56.90, 41.90, 57.40, 56.00, 63.80, 69.50,
        70.90, 52.80, 55.60, 49.90, 52.70, 65.30, 62.30, 51.30, 15.70, 5.30,
        3.70, 6.10, 1.90, 5.50, 1.50, 1.80, 3.20, 2.60, 18.40, 21.30,
        17.00, 12.50, 37.10, 41.10, 19.50, 14.30, 10.50, 15.00, 10.70, 15.60,
        17.80, 39.30, 50.00, 43.50, 45.60, 39.60, 60.30, 66.40, 57.70, 49.10
    ],
    "B": [
        28.15, 36.05, 53.05, 28.30, 54.15, 44.80, 55.90, 54.70, 64.00, 68.25,
        68.90, 48.60, 52.65, 48.75, 52.35, 64.35, 62.45, 50.00, 13.40, 4.60,
        3.45, 8.00, 3.10, 8.70, 2.65, 3.15, 5.55, 5.00, 23.95, 27.35,
        21.95, 15.05, 33.70, 37.55, 23.60, 18.70, 14.70, 20.55, 15.25, 21.40,
        23.95, 40.55, 48.20, 41.40, 40.75, 35.20, 55.45, 60.50, 49.00, 41.35
    ],
    "C": [
        33.15, 42.10, 63.85, 35.05, 64.20, 48.00, 67.10, 68.00, 71.80, 78.50,
        78.00, 59.40, 57.40, 57.10, 57.70, 66.10, 60.10, 45.90, 17.50, 6.40,
        4.60, 7.90, 2.50, 6.50, 2.30, 3.15, 4.20, 4.00, 15.60, 18.30,
        15.10, 10.10, 42.60, 47.40, 18.60, 16.40, 12.10, 16.30, 12.10, 17.90,
        20.90, 51.40, 63.20, 53.90, 56.60, 50.50, 70.70, 76.50, 68.10, 59.10
    ]
}
df_cpu = pd.DataFrame(cpu_data)

# 2. Reconstruct GPU data (from new turn image)
gpu_data = {
    "A": [
        48.50, 51.20, 49.80, 47.30, 46.10, 52.40, 41.50, 43.80, 48.90, 50.30,
        54.60, 42.10, 51.00, 40.80, 62.30, 65.40, 45.70, 31.20, 12.40, 8.70,
        7.90, 14.50, 4.20, 18.60, 5.10, 6.80, 11.20, 12.50, 58.40, 74.20,
        35.80, 68.90, 71.50, 38.60, 29.40, 22.10, 45.30, 24.80, 26.50, 31.00,
        34.20, 35.60, 38.90, 68.40, 77.20, 82.50
    ],
    "B": [
        48.70, 55.40, 54.10, 56.80, 54.30, 61.20, 58.60, 64.30, 66.80, 68.10,
        71.50, 53.60, 64.90, 53.50, 74.20, 76.50, 45.80, 18.40, 2.10, 1.80,
        1.70, 5.30, 0.80, 6.80, 0.90, 1.10, 3.50, 4.10, 38.60, 68.20,
        12.50, 42.40, 49.80, 10.20, 11.40, 7.50, 18.20, 7.90, 8.80, 12.30,
        14.80, 15.10, 17.60, 56.40, 58.20, 61.70
    ],
    "C": [
        54.12, 41.53, 38.64, 40.21, 37.14, 42.45, 28.31, 31.18, 36.55, 38.20,
        44.17, 31.84, 41.52, 33.41, 51.63, 53.18, 45.76, 32.85, 8.41, 6.25,
        5.91, 10.53, 2.14, 12.44, 3.51, 4.28, 8.12, 9.35, 42.62, 62.21,
        28.74, 56.45, 59.12, 24.56, 22.23, 14.41, 28.65, 12.18, 13.52, 15.84,
        17.29, 14.51, 13.93, 42.37, 54.62, 59.28
    ]
}
# Make sure array lengths match by slicing CPU to match GPU length (46 weeks)
# Since the GPU data table ends at 2027.5.7 (46 rows)
df_gpu = pd.DataFrame(gpu_data)
df_cpu_sliced = df_cpu.iloc[:46].copy()

# Correlations
corr_cpu = df_cpu_sliced[["A", "B", "C"]].corr()
corr_gpu = df_gpu[["A", "B", "C"]].corr()

# Mean Absolute Differences (MAE)
mae_cpu_AB = np.mean(np.abs(df_cpu_sliced["A"] - df_cpu_sliced["B"]))
mae_cpu_AC = np.mean(np.abs(df_cpu_sliced["A"] - df_cpu_sliced["C"]))
mae_cpu_BC = np.mean(np.abs(df_cpu_sliced["B"] - df_cpu_sliced["C"]))
avg_mae_cpu = np.mean([mae_cpu_AB, mae_cpu_AC, mae_BC_placeholder := mae_cpu_BC])

mae_gpu_AB = np.mean(np.abs(df_gpu["A"] - df_gpu["B"]))
mae_gpu_AC = np.mean(np.abs(df_gpu["A"] - df_gpu["C"]))
mae_gpu_BC = np.mean(np.abs(df_gpu["B"] - df_gpu["C"]))
avg_mae_gpu = np.mean([mae_gpu_AB, mae_gpu_AC, mae_gpu_BC])

print("### CPU VERSION STABILITY METRICS (F12 + F24, 100 Repeats)")
print("Pearson Correlation Matrix (CPU):")
print(corr_cpu.to_markdown())
print(f"Average MAE among CPU runs: {avg_mae_cpu:.2f}%")
print(f"Worst-case MAE (B vs C): {mae_cpu_BC:.2f}%")
print(f"Maximum absolute difference in CPU runs: {np.max(np.abs(df_cpu_sliced.values - df_cpu_sliced.values.mean(axis=1, keepdims=True))):.2f}%")
print("\n")

print("### GPU VERSION STABILITY METRICS (M1980 only, 100 Repeats)")
print("Pearson Correlation Matrix (GPU):")
print(corr_gpu.to_markdown())
print(f"Average MAE among GPU runs: {avg_mae_gpu:.2f}%")
print(f"Worst-case MAE (B vs C): {mae_gpu_BC:.2f}%")
# Maximum single-week absolute difference between any two runs in GPU
gpu_vals = df_gpu.values
max_diff_gpu = 0
for i in range(len(gpu_vals)):
    diffs = [abs(gpu_vals[i,0]-gpu_vals[i,1]), abs(gpu_vals[i,0]-gpu_vals[i,2]), abs(gpu_vals[i,1]-gpu_vals[i,2])]
    max_diff_gpu = max(max_diff_gpu, max(diffs))
print(f"Maximum single-week difference between any two runs in GPU: {max_diff_gpu:.2f}%")
print("\n")

print("### COMPARATIVE STABILITY SUMMARY")
comparison_table = pd.DataFrame({
    "Metric": ["Min Pearson Correlation", "Max Pearson Correlation", "Average MAE between Runs", "Worst-case MAE", "Max Single-Week Deviation"],
    "CPU Version": [corr_cpu.min().min(), corr_cpu.replace(1.0, np.nan).max().max(), avg_mae_cpu, mae_cpu_BC, np.max([np.max(np.abs(df_cpu_sliced["A"]-df_cpu_sliced["B"])), np.max(np.abs(df_cpu_sliced["A"]-df_cpu_sliced["C"])), np.max(np.abs(df_cpu_sliced["B"]-df_cpu_sliced["C"]))])],
    "GPU Version": [corr_gpu.min().min(), corr_gpu.replace(1.0, np.nan).max().max(), avg_mae_gpu, mae_gpu_BC, max_diff_gpu]
})
print(comparison_table.to_markdown(index=False))
