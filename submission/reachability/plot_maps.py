"""Render workspace_maps.npz into workspace_maps.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, Patch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

d = np.load("workspace_maps.npz")
xs, ys = d["xs"], d["ys"]
MODES = [("topdown_z02", "俯抓 · 指尖贴桌面 (TCP z=2cm)"),
         ("topdown_z15", "俯视 · 搬运/投放高度 (z=15cm)"),
         ("horizontal_z06", "水平前伸 · z=6cm")]
cmap = ListedColormap(["#2e9d5b", "#a6d96a", "#fdae61", "#d7d7d7"])
norm = BoundaryNorm([0, 10, 30, 45, 1000], cmap.N)

fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), constrained_layout=True)
for r, g in enumerate(("G", "H")):
    for c, (m, title) in enumerate(MODES):
        ax = axes[r, c]
        L, R = d[f"{g}__left__{m}"], d[f"{g}__right__{m}"]
        best = np.fmin(L, R)
        best = np.where(np.isnan(best), 999, best)
        # plot with y on horizontal axis (robot's left on the left), x upward = away from robot
        ax.pcolormesh(-ys, xs, best, cmap=cmap, norm=norm, shading="nearest")
        both = (np.nan_to_num(L, nan=999) <= 30) & (np.nan_to_num(R, nan=999) <= 30)
        ax.contour(-ys, xs, both.astype(float), levels=[0.5], colors="#1f4e9a", linewidths=1.6)
        ax.add_patch(Rectangle((-0.575, -0.045), 1.2, 1.0, fill=False, lw=1.2, ec="k"))
        for yy, lab in ((0.29, "左臂"), (-0.29, "右臂")):
            ax.plot(-yy, 0.0, marker="s", ms=9, color="k")
            ax.text(-yy, -0.035, lab, ha="center", va="top", fontsize=9)
        ax.plot(0.008, 0.082, marker="^", ms=8, color="#7b3294")
        ax.set_xlim(-0.65, 0.65); ax.set_ylim(-0.08, 0.97); ax.set_aspect("equal")
        ax.set_title(f"{g} 型夹爪 — {title}", fontsize=11)
        ax.set_xlabel("← 机器人左侧    y (m)    右侧 →"); ax.set_ylabel("x (m) 远离机器人 ↑")
        ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6]); ax.set_xticklabels(["0.6", "0.3", "0", "-0.3", "-0.6"])
        ax.grid(alpha=0.25)
handles = [Patch(color="#2e9d5b", label="≤10° 可正对/竖直"), Patch(color="#a6d96a", label="10–30° 需倾斜，可用"),
           Patch(color="#fdae61", label="30–45° 勉强"), Patch(color="#d7d7d7", label=">45° 或不可达"),
           plt.Line2D([], [], color="#1f4e9a", lw=1.6, label="蓝线内：双臂都 ≤30°（可双臂协作）"),
           plt.Line2D([], [], marker="^", color="#7b3294", ls="", label="头部相机")]
fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04), fontsize=10)
fig.suptitle("桌面双臂平台可达性：每个点取左右臂中较好的一只，颜色 = 夹爪最小偏离角（相对理想方向）", fontsize=13)
fig.savefig("workspace_maps.png", dpi=130, bbox_inches="tight")
print("saved")
