"""r02 伽利略轉換：火車上和月台上的碼錶永遠一樣。

對應逐字稿 02 Michelson–Morley 實驗與伽利略轉換 [00:03:06]–[00:04:22]：
火車以速度 v 前進，車上的人在車廂裡「亂走一通」，車上座標叫 x′；
月台上的人看他的位置是 x = x′ + vt，而 t′ = t（牛頓的看法，想當然爾）。
兩人一開始對時，車上的人走到某處心臟病發、按停碼錶，月台上的人看到也按停：兩個讀數一模一樣。

這支演示照講者的牛頓式說法畫（速度遠小於光速時正確）；後面幾支會看到這個「想當然爾」在光速附近不成立。

核對：
1. sr.galilean(t, x, v) 給出 t′ = t、x′ = x − vt，與手算一致。
2. 車上的人在車廂座標的軌跡 x′(t′)，換到月台再換回來，回到原軌跡。
3. 兩個碼錶在「死亡事件」的讀數相同。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import galilean, MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402

v = 2.0                       # 火車速度（公尺／秒，遠小於光速）
T_DIE = 6.0                   # 心臟病發的時刻（秒）
CAR = 8.0                     # 車廂長（公尺）


def walk(tp):
    """車上的人在車廂座標 x′ 的「亂走一通」。"""
    return 3.0 + 1.6 * np.sin(0.9 * tp) + 0.25 * tp


ts = np.linspace(0, 8, 81)
x_train = walk(np.minimum(ts, T_DIE))                     # 死後就停在原地（相對車廂）
x_platform = x_train + v * ts                             # 月台看到的位置

# ---- 核對 ----
tp, xp = galilean(ts, x_platform, v)
assert np.allclose(tp, ts) and np.allclose(xp, x_platform - v * ts)
ok("sr.galilean：t′ = t、x′ = x − vt，與手算一致")
assert np.allclose(xp, x_train)
ok("月台軌跡換回車廂座標，正好是車上的人自己記的 x′(t′)")
reading_train = T_DIE                                     # 車上的人按停時自己碼錶的讀數
reading_platform = galilean(T_DIE, walk(T_DIE) + v * T_DIE, v)[0]
assert reading_platform == reading_train
ok(f"死亡事件：車上碼錶 {reading_train:.2f} s = 月台碼錶 {reading_platform:.2f} s")

fig = plt.figure(figsize=(9, 5.4))
title(fig, "伽利略轉換：t′ = t，x′ = x − vt", "火車以 v = 2 m/s 前進；車上的人亂走一通，6 秒時心臟病發，兩人同時按停碼錶")
ax = fig.add_axes([0.05, 0.47, 0.9, 0.36])
axp = fig.add_axes([0.08, 0.08, 0.38, 0.3])
axt = fig.add_axes([0.58, 0.08, 0.38, 0.3])


def clock(ax, x, y, reading, color, label, stopped):
    ax.add_patch(FancyBboxPatch((x - 1.6, y - 0.45), 3.2, 0.9, boxstyle="round,pad=0.05",
                                fc="white", ec=color, lw=2))
    ax.text(x, y, f"{reading:5.2f} s", ha="center", va="center", fontsize=12, family="monospace",
            color=color, fontweight="bold")
    ax.text(x, y + 0.75, label + ("（已按停）" if stopped else ""), ha="center", fontsize=9, color=color)


def update(k):
    t = ts[k]
    stopped = t >= T_DIE
    shown = min(t, T_DIE)
    ax.cla()
    ax.set_xlim(-1, 30)
    ax.set_ylim(-1.2, 3.6)
    ax.axis("off")
    ax.plot([-1, 30], [-0.2, -0.2], color=GREY, lw=3)                       # 月台
    for m in range(0, 31, 5):
        ax.plot([m, m], [-0.35, -0.05], color=GREY, lw=1)
        ax.text(m, -0.75, f"{m}", ha="center", fontsize=8, color=GREY)
    ax.text(29.5, -1.15, "月台座標 x（公尺）", ha="right", fontsize=8, color=GREY)
    x0 = v * t                                                              # 車廂左端
    ax.add_patch(Rectangle((x0, 0), CAR, 1.3, fc="#DCE6F2", ec=COLORS[0], lw=2))
    ax.annotate("", xy=(x0 + CAR + 1.4, 0.65), xytext=(x0 + CAR + 0.2, 0.65),
                arrowprops=dict(arrowstyle="->", color=COLORS[0], lw=2))
    xpos = x0 + walk(min(t, T_DIE))
    ax.plot(xpos, 0.55, "o", ms=13, color=COLORS[2] if stopped else ACCENT)
    ax.text(xpos, 1.0, "✝" if stopped else "人", ha="center", fontsize=12)
    clock(ax, x0 + CAR / 2, 2.45, shown, COLORS[0], "車上碼錶", stopped)
    clock(ax, 27.0, 2.45, shown, COLORS[1], "月台碼錶", stopped)
    for a, xs, lab, col in ((axp, x_platform, "月台看到的位置 x", COLORS[1]), (axt, x_train, "車上記的位置 x′", COLORS[0])):
        a.cla()
        a.plot(ts[:k + 1], xs[:k + 1], color=col, lw=2)
        a.axvline(T_DIE, color=COLORS[2], ls="--", lw=1)
        a.set_xlim(0, 8)
        a.set_ylim(0, 22 if a is axp else 8)
        a.set_xlabel("時間 t = t′（秒）", fontsize=9)
        a.set_title(lab, fontsize=10, color=col)
    axp.text(T_DIE + 0.1, 1, "按停", color=COLORS[2], fontsize=8)


save_gif(fig, update, frames=len(ts), script_file=__file__, fps=10)
