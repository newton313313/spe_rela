"""r14 同時線會傾斜：Minkowski 時空圖。

對應第三版逐字稿 08〈同時性的相對性〉與 09〈時間的定義與事件快照〉開頭 [00:27:20]：同樣的兩個事件
（光碰到車頭、碰到車尾），在火車上的測量座標系是同時的，在月台上卻不是同時的。

演示：時空圖（橫軸 x、縱軸 t，c = 1）上畫出以速度 v 運動的火車系的「同時線」t′ = 常數。
它們是斜率為 v 的直線（在 t 對 x 的圖上），v 越大傾斜越多；光錐（45° 線）不動。
取兩個在月台系同時的事件 P、Q（t = 0、x = ±1），隨著 v 掃過，它們的 t′ 差 = −2γv，
只有 v = 0 時才同時。也取兩個在火車系同時的事件，看它們在月台系的時間差。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS, gamma, inverse_lorentz, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

P, Q = (0.0, -1.0), (0.0, 1.0)      # 月台系同時的兩事件 (t, x)


def sim_line(tp_value, v, xs):
    """火車系 t′ = tp_value 那條同時線在月台系的 t(x)。"""
    xp = np.linspace(-6, 6, 50)
    t, x = inverse_lorentz(np.full_like(xp, tp_value), xp, v)
    return np.interp(xs, x, t)


# ---- 核對 ---------------------------------------------------------------------------------
for v in (-0.6, 0.3, 0.8):
    xp = np.array([-2.0, 3.0])
    t, x = inverse_lorentz(np.array([1.0, 1.0]), xp, v)
    slope = (t[1] - t[0]) / (x[1] - x[0])
    assert np.isclose(slope, v)
    tp_check, _ = lorentz(t, x, v)
    assert np.allclose(tp_check, 1.0)
ok("同時線 t′ = 常數在時空圖上的斜率等於 v，線上的事件 t′ 相等（兩種轉換方向互相核對）")
for v in (0.2, 0.5, 0.7):
    dtp = lorentz(*Q, v)[0] - lorentz(*P, v)[0]
    assert np.isclose(dtp, -2 * gamma(v) * v)
ok("月台系同時的 P、Q，在火車系的時間差 = −2γv：v ≠ 0 就不同時")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 5.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
title(fig, "同時線會傾斜", "火車系的「同時」t′ = 常數，是月台時空圖上斜率 v 的直線；月台系同時的 P、Q 在火車系不同時")
FRAMES = 72
vs = 0.75 * np.sin(np.linspace(0, 2 * np.pi, FRAMES, endpoint=False))
xs = np.linspace(-3, 3, 200)
hist = []


def update(k):
    v = vs[k]
    ax.cla(); bx.cla()
    ax.plot(xs, xs, color="#E6B800", lw=1.5); ax.plot(xs, -xs, color="#E6B800", lw=1.5)
    for c in np.arange(-3, 3.5, 0.5):
        ax.plot(xs, sim_line(c, v, xs), color=COLORS[0], lw=0.8, alpha=0.6)
    ax.plot(xs, sim_line(0.0, v, xs), color=COLORS[0], lw=2.5, label="火車系的同時線 t′ = 0")
    ax.axhline(0, color=GREY, lw=1.5, label="月台系的同時線 t = 0")
    # 火車上的人（x′ = 0）的世界線
    tt = np.linspace(-3, 3, 50)
    ax.plot(v * tt, tt, color=COLORS[2], lw=2, label="火車上的人 x′ = 0")
    for (pt, name) in ((P, "P"), (Q, "Q")):
        ax.plot(pt[1], pt[0], "o", color=ACCENT, ms=10)
        ax.text(pt[1] + 0.12, pt[0] + 0.15, f"{name}  t′ = {lorentz(*pt, v)[0]:+.2f}", fontsize=10, color=ACCENT)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("t（月台系）")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"v = {v:+.2f}c", fontsize=11)
    dtp = lorentz(*Q, v)[0] - lorentz(*P, v)[0]
    hist.append((v, dtp))
    if k == 0:
        del hist[:-1]
    vv = np.linspace(-0.8, 0.8, 200)
    bx.plot(vv, -2 * gamma(vv) * vv, color=COLORS[0], lw=2, label="t′_Q − t′_P = −2γv")
    bx.plot([v], [dtp], "o", color=ACCENT, ms=10)
    bx.axhline(0, color=GREY, lw=1); bx.axvline(0, color=GREY, lw=1)
    bx.set_xlabel("火車速度 v（c）"); bx.set_ylabel("火車系裡 Q 與 P 的時間差")
    bx.set_title("月台上同時，火車上不同時", fontsize=11)
    bx.legend(fontsize=9, loc="upper right")
    fig.subplots_adjust(top=0.84, wspace=0.3)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
