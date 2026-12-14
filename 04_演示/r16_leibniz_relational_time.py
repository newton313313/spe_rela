"""r16 萊布尼茨的關係時間：構形回到原狀，時間算不算流逝？

對應第三版逐字稿 10〈萊布尼茨的時間觀與時間之箭〉[00:32:05]–[00:32:37]：萊布尼茨認為一切來自事物的
相對關係。假設三個球動了一下、又回來，我們真的有方法判斷時間的流逝嗎？一旦所有事物的相對關係回到
原本的樣子，那等於時間沒有流逝。

演示：三顆球各自運動，而且整組還一起往右漂移。上排看球在空間裡的絕對位置：一個週期後整組已經
移到別處；下排只看三顆球的相對關係（三個兩兩距離），用「構形距離」
    D(t) = √Σ (d_ij(t) − d_ij(0))²
衡量相對關係離初始狀態多遠。一個週期後 D 回到 0：若時間只是相對關係，這時等於沒有時間流逝；
但絕對位置確實不同了（牛頓的絕對空間會說「動過了」）。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

PERIOD = 1.0
DRIFT = np.array([1.2, 0.0])               # 整組每個週期的漂移
P0 = np.array([[0.0, 0.0], [1.6, 0.4], [0.7, 1.5]])
AMP = np.array([[0.5, 0.3], [-0.4, 0.5], [0.3, -0.6]])
PHASE = np.array([0.0, 2.1, 4.0])


def positions(t):
    w = 2 * np.pi * t / PERIOD
    osc = AMP * np.stack([np.sin(w + PHASE), np.sin(2 * w + PHASE)], axis=1)
    return P0 + osc + DRIFT * t


def pair_dists(p):
    return np.array([np.linalg.norm(p[i] - p[j]) for i, j in ((0, 1), (1, 2), (0, 2))])


def config_distance(t):
    return np.linalg.norm(pair_dists(positions(t)) - pair_dists(positions(0.0)))


# ---- 核對 ---------------------------------------------------------------------------------
assert config_distance(PERIOD) < 1e-12
ok("一個週期後三個兩兩距離回到初值：構形距離 D = 0")
shift = np.linalg.norm(positions(PERIOD) - positions(0.0), axis=1)
assert np.allclose(shift, np.linalg.norm(DRIFT))
ok(f"但每顆球的絕對位置都移動了 {np.linalg.norm(DRIFT):.2f}（整組平移）")
mid = np.array([config_distance(t) for t in np.linspace(0.05, 0.95, 19)])
assert mid.min() > 1e-3
ok(f"週期中間構形確實改變過：D 最大 {mid.max():.2f}")
# 另一種算法：去掉質心後的構形相同（只差平移）
c0 = positions(0.0) - positions(0.0).mean(0)
c1 = positions(PERIOD) - positions(PERIOD).mean(0)
assert np.allclose(c0, c1)
ok("去掉質心後，週期始末的構形逐點相同（第二種核對）")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 6.6), gridspec_kw=dict(height_ratios=[1.3, 1]))
title(fig, "萊布尼茨：時間是事物的相對關係？", "上：絕對位置（整組在漂移）；下：只看相對關係的構形距離 D，一個週期後回到 0")
FRAMES = 72
ts = np.linspace(0, PERIOD, FRAMES)
D_all = np.array([config_distance(t) for t in ts])


def update(k):
    t = ts[k]
    ax.cla(); bx.cla()
    p0, p = positions(0.0), positions(t)
    ax.plot(*np.vstack([p0, p0[:1]]).T, color=GREY, ls="--", lw=1)
    ax.plot(*p0.T, "o", color=GREY, ms=10, alpha=0.5)
    ax.plot(*np.vstack([p, p[:1]]).T, color=COLORS[0], lw=1.5)
    for i in range(3):
        ax.plot(*p[i], "o", color=COLORS[i + 1], ms=16)
    ax.text(-0.6, 2.3, "灰色：t = 0 的位置", fontsize=9, color=GREY)
    if k == FRAMES - 1:
        ax.text(1.3, 2.3, "形狀與 t = 0 完全相同，只是整組搬到右邊", fontsize=10, color=ACCENT)
    ax.set_xlim(-0.8, 3.6); ax.set_ylim(-0.6, 2.6); ax.set_aspect("equal")
    ax.set_title(f"三顆球的絕對位置　t = {t:.2f}（週期 = 1）", fontsize=11)
    bx.plot(ts, D_all, color=GREY, lw=1, alpha=0.5)
    bx.plot(ts[: k + 1], D_all[: k + 1], color=COLORS[2], lw=2.5)
    bx.plot([t], [D_all[k]], "o", color=ACCENT, ms=9)
    bx.set_xlim(0, PERIOD); bx.set_ylim(-0.05, D_all.max() * 1.15)
    bx.set_xlabel("時間 t"); bx.set_ylabel("構形距離 D")
    bx.set_title("相對關係離初始狀態多遠", fontsize=11)
    fig.subplots_adjust(top=0.84, hspace=0.45)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
