"""r08 到底是誰在動？火車和月台互相看對方以 v 移動。

對應逐字稿 04 Maxwell 方程與相對性原理 [00:12:54]–[00:13:47]：
月台上的人看火車以定速度 v 前進；火車上的人看月台以 v 往反方向退。
如果沒有任何現象能判斷誰在動，運動就是相對的；牛頓的絕對時空則認為有一個絕對座標，可以判斷誰真的在動。

動畫前半段用月台系畫：月台不動、火車往右；後半段換成火車系：火車不動、月台往左。
兩段裡車上和月台上各有一顆一樣的鐘擺（車上做的實驗），在各自的系裡看起來完全一樣，所以分不出誰在動。
圖中的長度照相對論畫：在對方的系裡，運動的那一方順著運動方向縮成 1/γ（v = 0.6c，縮成 0.8）。

核對：
1. 用 lorentz 把月台的世界線 x = 0 換到火車系：速度是 −v。
2. 速度合成：火車上靜止的東西在月台系的速度 = (0 + v)/(1 + 0·v) = v；兩系的相對速度大小相同、方向相反。
3. 兩系的長度縮短比例相同（都是 1/γ），對稱。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import gamma, lorentz, MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402

V = 0.6
G = gamma(V)
t = np.linspace(0, 5, 50)
tp, xp = lorentz(t, np.zeros_like(t), V)                  # 月台原點在火車系的軌跡
v_platform = np.polyfit(tp, xp, 1)[0]
assert abs(v_platform + V) < 1e-12
ok(f"月台在火車系的速度 = {v_platform:+.3f} c（火車在月台系是 {V:+.3f} c）")
add = lambda u, v: (u + v) / (1 + u * v)
assert abs(add(0.0, V) - V) < 1e-15 and abs(add(0.0, -V) + V) < 1e-15
ok("速度合成：車上靜止的物體在月台系速度 v，月台上靜止的物體在火車系速度 −v")
# 長度：在對方的系裡「同一時刻」量兩端。火車頭 x′ = 4：找它在月台系 t = 0 的事件
from scipy.optimize import brentq  # noqa: E402
from sr import inverse_lorentz  # noqa: E402


def measured_length(L_rest, v):
    """原長 L_rest、以 v 運動的物體，在觀測者系同一時刻 t = 0 量兩端的距離。"""
    tp = brentq(lambda tp: inverse_lorentz(tp, L_rest, v)[0], -10, 10)   # 前端事件使 t = 0
    return inverse_lorentz(tp, L_rest, v)[1] - inverse_lorentz(0.0, 0.0, v)[1]


len_platform_sees = measured_length(4.0, V)        # 月台系量火車
len_train_sees = measured_length(6.0, -V)          # 火車系量月台
assert abs(len_platform_sees - 4.0 / G) < 1e-12 and abs(len_train_sees - 6.0 / G) < 1e-12
ok(f"兩系看對方的長度都縮成 1/γ = {1 / G:.3f}")

TRAIN, PLAT = 4.0, 6.0                                     # 各自的原長
half = 40
frames = 2 * half


def pendulum(ax, x0, y0, ph, col):
    ang = 0.5 * np.sin(ph)
    bx, by = x0 + 0.55 * np.sin(ang), y0 - 0.55 * np.cos(ang)
    ax.plot([x0, bx], [y0, by], color=col, lw=1.5)
    ax.plot(bx, by, "o", color=col, ms=7)


fig, ax = plt.subplots(figsize=(9.5, 4.6))
fig.subplots_adjust(top=0.8, bottom=0.05, left=0.02, right=0.98)
title(fig, "到底是誰在動？", "前半段：月台系（火車往右）　後半段：火車系（月台往左）　v = 0.6c；兩邊的鐘擺看起來一模一樣")


def update(k):
    ax.cla()
    ax.set_xlim(-6, 10)
    ax.set_ylim(-1.6, 2.6)
    ax.axis("off")
    in_platform = k < half
    s = (k % half) / half * 6 - 3                            # 對方位移
    ph = 0.35 * k
    if in_platform:
        px, tx = -3.0, s                                     # 月台不動
        plat_len, train_len = PLAT, TRAIN / G
        label = "月台系：月台靜止，火車以 +0.6c 向右"
        col = COLORS[1]
    else:
        tx, px = 0.0, -s - 3                                 # 火車不動，月台往左
        plat_len, train_len = PLAT / G, TRAIN
        label = "火車系：火車靜止，月台以 −0.6c 向左"
        col = COLORS[0]
    ax.add_patch(Rectangle((px, -1.0), plat_len, 0.5, fc="#E6EFE6", ec=COLORS[1], lw=2))
    ax.text(px + plat_len / 2, -1.45, f"月台（長 {plat_len:.1f}）", ha="center", fontsize=9, color=COLORS[1])
    ax.add_patch(Rectangle((tx, 0.2), train_len, 1.1, fc="#E3EAF4", ec=COLORS[0], lw=2))
    ax.text(tx + train_len / 2, 1.5, f"火車（長 {train_len:.1f}）", ha="center", fontsize=9, color=COLORS[0])
    pendulum(ax, tx + train_len / 2, 1.15, ph, COLORS[0])
    ax.plot([px + plat_len / 2 - 0.4] * 2, [-0.5, 0.35], color=COLORS[1], lw=2)     # 月台上的支架
    ax.plot([px + plat_len / 2 - 0.4, px + plat_len / 2], [0.35, 0.35], color=COLORS[1], lw=2)
    pendulum(ax, px + plat_len / 2, -0.55 + 0.9, ph, COLORS[1])
    arrow_x = tx + train_len + 0.3 if in_platform else px - 0.3
    d = 1 if in_platform else -1
    ax.annotate("", xy=(arrow_x + d * 1.0, 0.75 if in_platform else -0.75), xytext=(arrow_x, 0.75 if in_platform else -0.75),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2.5))
    ax.text(2, 2.25, label, ha="center", fontsize=12, color=col, fontweight="bold")


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
