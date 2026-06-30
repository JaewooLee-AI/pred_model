import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.dates import date2num
import os

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

# 마스터 차트 시각화 (전체 시계열)
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(24, 12))

# 1. 배경 히트맵 (Trend_Score_Final: 0~3점)
# 점수에 따라 알파(투명도) 값을 다르게 설정하여 진하기 조절
# 0: 투명, 1: 옅은 빨강 (0.15), 2: 중간 빨강 (0.3), 3: 진한 빨강 (0.5)
scores = df['Trend_Score_Final'].values
dates = df['Date'].values

in_block = False
current_score = 0
start_idx = 0

alpha_map = {0: 0.0, 1: 0.15, 2: 0.3, 3: 0.5}

for i in range(len(df)):
    if scores[i] != current_score:
        if in_block and current_score > 0:
            ax.axvspan(dates[start_idx], dates[i-1], color='red', alpha=alpha_map[current_score], lw=0)
        
        current_score = scores[i]
        start_idx = i
        in_block = (current_score > 0)

if in_block and current_score > 0:
    ax.axvspan(dates[start_idx], dates[-1], color='red', alpha=alpha_map[current_score], lw=0)

# 2. Two-Track HMM 파동 라인 컬러링
# 상태 1 (상승 파동) -> LimeGreen, 상태 0 (하락 파동) -> OrangeRed
x = date2num(dates)
y = df['SP500_Close'].values
states = df['SP500_TwoTrack_State'].values

points = np.array([x, y]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

colors = []
for i in range(len(states) - 1):
    colors.append('limegreen' if states[i] == 1 else 'orangered')

lc = LineCollection(segments, colors=colors, linewidth=2.5, alpha=0.9)
ax.add_collection(lc)

ax.set_yscale('log')
ax.autoscale()
ax.set_title("S&P500 Master Heatmap (3-Indicator OR Ensemble) & Two-Track HMM Waves", fontsize=24, fontweight='bold', pad=20, color='white')
ax.set_ylabel("S&P500 Close Index (Log Scale)", fontsize=16, color='lightgray')

# 범례 커스텀
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
red_patch_3 = mpatches.Patch(color='red', alpha=0.5, label='Heatmap Score 3 (Crash / Lehman)')
red_patch_2 = mpatches.Patch(color='red', alpha=0.3, label='Heatmap Score 2 (Danger / Tapering)')
red_patch_1 = mpatches.Patch(color='red', alpha=0.15, label='Heatmap Score 1 (Warning / Covid)')
line_up = mlines.Line2D([], [], color='limegreen', lw=3, label='Two-Track: Wave UP')
line_down = mlines.Line2D([], [], color='orangered', lw=3, label='Two-Track: Wave DOWN')
ax.legend(handles=[red_patch_3, red_patch_2, red_patch_1, line_up, line_down], loc='upper left', fontsize=14, framealpha=0.2)

ax.grid(True, alpha=0.2, linestyle='--')
plt.tight_layout()

# 아티팩트 디렉토리에 저장
out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Master_Heatmap_TwoTrack.png'
plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor(), edgecolor='none')
print(f"✅ 마스터 차트 시각화 완료: {out_path}")
