"""r23 等速度運動換個慣性系仍是等速度：轉換必須把直線世界線變成直線。

對應逐字稿第 12 節〈長度收縮、橫向尺度與空間對稱性〉[00:43:15]–[00:43:48]：
「從一個慣性座標系轉到另外一個……造成它從一個等速度運動，另外一個人看卻變成加速運動，
這樣能量會無止境的增加，而且沒有力源。」

左：一條等速度世界線 x = x₀ + u t，經過洛侖茲轉換（v 從 0 增加）仍是直線，只是斜率變了。
右：同一條世界線經過一個假想的非線性轉換 x' = x − vt − a v t²，變成曲線：
在新座標系裡物體在加速，動能隨時間變化，卻找不到力源。
程式核對：洛侖茲轉換後世界線的二階差分為 0（速度相同、無加速度），
非線性轉換後二階差分不為 0；動能在洛侖茲情形固定、非線性情形一直變。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

X0, U, A = 0.3, 0.4, 0.15
t = np.linspace(0, 4, 401)
x = X0 + U * t


def fake(t, x, v):
    """假想的非線性轉換：時間不變，位置多一個 t² 項。"""
    return t, x - v * t - A * v * t ** 2


def accel_ok(tp, xp):
    """把 x'(t') 以等距 t' 重新取樣後，二階差分的最大絕對值。"""
    tt = np.linspace(tp.min(), tp.max(), 401)
    xx = np.interp(tt, tp, xp)
    return np.abs(np.diff(xx, 2)).max() / (tt[1] - tt[0]) ** 2


for v in (0.2, 0.5, 0.8):
    tl, xl = lorentz(t, x, v)
    assert accel_ok(tl, xl) < 1e-9
    u_l = np.gradient(xl, tl)
    assert np.ptp(u_l) < 1e-9 and np.isclose(u_l[0], (U - v) / (1 - U * v))
ok("洛侖茲轉換後的世界線加速度為 0，速度是定值 (u − v)/(1 − uv)")
tf, xf = fake(t, x, 0.5)
assert np.isclose(accel_ok(tf, xf), 2 * A * 0.5, rtol=1e-3)
ok(f"假想轉換後的加速度 = 2av = {2 * A * 0.5:.2f} ≠ 0：等速度在新座標系變成加速")
ke_l = 0.5 * np.gradient(lorentz(t, x, 0.5)[1], lorentz(t, x, 0.5)[0]) ** 2
ke_f = 0.5 * np.gradient(xf, tf) ** 2
assert np.ptp(ke_l) < 1e-9 and np.ptp(ke_f) > 0.05
ok("動能（非相對論近似 ½u²，只用來比較）：洛侖茲情形固定，假想轉換情形一直變")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 60
vs = np.r_[np.linspace(0, 0.8, 45), np.full(15, 0.8)]
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
title(fig, "等速度換個慣性系仍是等速度", "左：洛侖茲轉換，直線還是直線｜右：假想的非線性轉換，直線被扭彎（無力源的加速）")
fig.subplots_adjust(top=0.80, wspace=0.28)


def update(k):
    v = vs[k]
    for ax in axes:
        ax.cla()
        ax.plot(x, t, color=GREY, ls="--", lw=1.5, label="原來的世界線")
    tl, xl = lorentz(t, x, v)
    axes[0].plot(xl, tl, color=COLORS[1], lw=3, label="轉換後")
    axes[0].set_title(f"洛侖茲轉換 v = {v:.2f}：速度 {round((U - v) / (1 - U * v), 6) + 0.0:+.2f}，加速度 0", fontsize=10.5)
    tf, xf = fake(t, x, v)
    axes[1].plot(xf, tf, color=COLORS[2], lw=3, label="轉換後")
    axes[1].set_title(f"假想轉換 v = {v:.2f}：加速度 {2 * A * v:.2f}", fontsize=10.5)
    for ax in axes:
        ax.set(xlim=(-3.5, 2.5), ylim=(0, 6.5), xlabel="x", ylabel="t")
        ax.legend(loc="upper left", fontsize=9)


save_gif(fig, update, F, script_file=__file__, fps=10)
