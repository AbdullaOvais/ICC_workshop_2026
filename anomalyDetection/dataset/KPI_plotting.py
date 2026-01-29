import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

# -----------------------------
# Configuration
# -----------------------------
num_kpis = 40
num_points = 100
start_date = "2025-01-01"
output_file = "kpis_over_time.png"

np.random.seed(42)

# -----------------------------
# Time index
# -----------------------------
time_index = pd.date_range(start=start_date, periods=num_points, freq="D")

# -----------------------------
# Generate KPI data
# -----------------------------
data = {}
for i in range(1, num_kpis + 1):
    base = np.random.uniform(50, 200)
    noise = np.random.normal(0, 6, size=num_points)
    trend = np.linspace(0, np.random.uniform(-20, 20), num_points)
    arr = base + trend + noise
    arr[:3] = np.nan
    arr[-3:] = np.nan
    data[f"KPI_{i:02d}"] = arr

df = pd.DataFrame(data, index=time_index)

# -----------------------------
# Create figure with extra overview subplot
# -----------------------------
fig = plt.figure(figsize=(14, num_kpis * 0.55 + 1))  # extra height for overview

# GridSpec: 1 row for overview + num_kpis rows for actual KPIs
import matplotlib.gridspec as gridspec
gs = gridspec.GridSpec(num_kpis + 1, 1, height_ratios=[0.5] + [0.55]*num_kpis, hspace=0.04)

# -----------------------------
# Overview subplot (top) with constant color
# -----------------------------
ax_overview = fig.add_subplot(gs[0])

# Constant color for all KPI windows on top
overview_color = "#BBBBBB"  # light gray
for i in range(num_kpis):
    ax_overview.bar(
        x=i,
        height=1,
        color=overview_color,
        alpha=0.6,
        edgecolor=None
    )

ax_overview.set_xlim(-0.5, num_kpis-0.5)
ax_overview.set_ylim(0, 1)
ax_overview.axis('off')  # hide axes

# -----------------------------
# Stacked KPI subplots
# -----------------------------
axes = []
for i in range(num_kpis):
    ax = fig.add_subplot(gs[i+1], sharex=None if i == 0 else axes[0])
    axes.append(ax)

# Colors for individual KPIs
base_cmap = plt.get_cmap("tab20")
colors = [base_cmap(i % 20) for i in range(num_kpis)]

for i, (column, ax) in enumerate(zip(df.columns, axes)):
    y = df[column].values
    x = df.index

    mask = ~np.isnan(y)
    if not mask.any():
        continue
    x_trimmed = x[mask]
    y_trimmed = y[mask]

    # Plot KPI line
    ax.plot(
        x_trimmed,
        y_trimmed,
        color=colors[i],
        linewidth=1.4
    )

    # Remove y-axis
    ax.set_yticks([])
    ax.tick_params(left=False)

    # Remove x-axis ticks except bottom
    if i < num_kpis - 1:
        ax.set_xticks([])
        ax.tick_params(bottom=False)

    # Subtle background per KPI
    ax.set_facecolor(to_rgba(colors[i], alpha=0.08))

# Remove x-axis label
axes[-1].set_xlabel("")

# -----------------------------
# Save PNG with no padding
# -----------------------------
plt.savefig(output_file, dpi=150, bbox_inches="tight", pad_inches=0)
plt.close()

print(f"Stacked KPI plot with constant overview color saved as {output_file}")
