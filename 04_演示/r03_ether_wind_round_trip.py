"""r03 以太風：光往前 c − v、往回 c + v，來回一趟變慢。

對應逐字稿 02 Michelson–Morley 實驗與伽利略轉換 [00:04:55]–[00:05:41]：
照以太說，我們在以太裡往前走，對我們來說以太風往後吹。
從車尾往前射光，速度是 c − v；打到車頭彈回來，速度是 c + v。
（講者口誤說「回來的那個時間叫做 c+v」，c + v 其實是回程的速度，時間是 L/(c+v)。）

來回總時間 L/(c−v) + L/(c+v) = 2L/(c(1 − v²/c²))，比沒有以太風時的 2L/c 長。
動畫上下兩列：沒有以太風、有以太風（v = 0.4c，誇大以便看清楚），同一條長 L 的車廂。

核對：
1. 數值模擬（小步長推進光脈衝、到端點反射）量到的去程、回程、總時間 = 公式。
2. 總時間 = 2L/(1 − v²)（c = 1），且大於 2L。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402

c, L, V = 1.0, 1.0, 0.4


def simulate(v, dt=1e-5):
    """在車廂座標裡推進光脈衝：去程速度 c − v，回程 c + v。回傳 (去程時間, 總時間)。"""
    x, t, t_front = 0.0, 0.0, None
    direction = +1
    while True:
        speed = (c - v) if direction > 0 else (c + v)
        x += direction * speed * dt
        t += dt
        if direction > 0 and x >= L:
            t_front = t - (x - L) / speed           # 修正最後一步超過的量
            x = L - (x - L) / speed * (c + v)
            direction = -1
        elif direction < 0 and x <= 0:
            return t_front, t + x / (c + v)


for v in (0.0, V):
    t1, tt = simulate(v)
    assert abs(t1 - L / (c - v)) < 1e-4 and abs(tt - 2 * L / (c * (1 - v ** 2))) < 1e-4, (v, t1, tt)
ok(f"v = {V}c：數值模擬去程 {L / (c - V):.4f}、總時間 {2 * L / (1 - V ** 2):.4f}，與公式一致")
assert 2 * L / (1 - V ** 2) > 2 * L
ok(f"有以太風的來回時間是無風時的 1/(1 − v²) = {1 / (1 - V ** 2):.3f} 倍")


def pos(t, v):
    """時間 t 時光脈衝在車廂裡的位置（0 = 車尾，L = 車頭），以及方向。"""
    t1 = L / (c - v)
    T = t1 + L / (c + v)
    if t <= t1:
        return (c - v) * t, +1, t, False
    if t <= T:
        return L - (c + v) * (t - t1), -1, t, False
    return 0.0, 0, T, True


T_wind = 2 * L / (1 - V ** 2)
frames = 70
tt = np.linspace(0, T_wind + 0.35, frames)

fig, axes = plt.subplots(2, 1, figsize=(9, 5))
fig.subplots_adjust(top=0.8, bottom=0.06, left=0.04, right=0.96, hspace=0.55)
title(fig, "以太風下的光：去程 c − v，回程 c + v", "車廂長 L，從車尾射光到車頭再彈回；v = 0.4c（誇大），計時器顯示經過的時間（單位 L/c）")


def update(k):
    t = tt[k]
    for ax, v, name in ((axes[0], 0.0, "沒有以太風"), (axes[1], V, "有以太風 v = 0.4c（往後吹）")):
        ax.cla()
        ax.set_xlim(-0.35, 1.75)
        ax.set_ylim(-0.4, 0.75)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), L, 0.35, fc="#EEF3F8", ec=COLORS[0], lw=2))
        ax.text(0, -0.2, "車尾", ha="center", fontsize=9, color=GREY)
        ax.text(L, -0.2, "車頭", ha="center", fontsize=9, color=GREY)
        x, d, t_shown, done = pos(t, v)
        if done:
            ax.plot(0, 0.175, "o", ms=12, color=COLORS[2])
            ax.text(0, 0.5, "回到車尾", ha="center", fontsize=9, color=COLORS[2])
        else:
            ax.plot(x, 0.175, "o", ms=12, color=ACCENT)
            ax.annotate("", xy=(x + 0.12 * d, 0.175), xytext=(x, 0.175),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2))
            spd = (c - v) if d > 0 else (c + v)
            ax.text(x, 0.5, f"速度 {spd:.1f}c", ha="center", fontsize=9, color=ACCENT)
        if v > 0:
            for yy in (0.06, 0.29):
                ax.annotate("", xy=(0.15, yy), xytext=(0.85, yy),
                            arrowprops=dict(arrowstyle="->", color=COLORS[3], lw=1, alpha=0.4))
        total = 2 * L / (c * (1 - v ** 2))
        ax.text(1.3, 0.3, f"{min(t, total):.2f}", fontsize=18, family="monospace", ha="center",
                color=COLORS[2] if (done or t >= total) else COLORS[0], fontweight="bold")
        ax.text(1.3, -0.08, f"回到車尾時 = {total:.2f}", fontsize=9, ha="center", color=GREY)
        ax.set_title(name, fontsize=11, loc="left", color=COLORS[1] if v == 0 else COLORS[3])


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
