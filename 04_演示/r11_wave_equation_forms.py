"""r11 物理定律的形式：伽利略轉換改變光速，洛侖茲轉換保持光速。

對應第三版逐字稿 06〈物理定律的形式與實驗驗證〉[00:18:55]–[00:20:40]：講者說，如果用伽利略轉換
把 Maxwell 方程搬到火車上，火車上預測的電磁現象會和月台上不一樣，特別是光速會不一樣，方程的形式
就得修改；愛因斯坦的相對性原理要求兩邊用同一個形式。

演示：t = 0 時在原點發出一個光脈衝，左右兩個波前在月台系以 ±c 傳播（c = 1）。
  ・伽利略轉換到以 v = 0.5 前進的火車系：兩個波前的速度變成 c − v 與 −(c + v)，不對稱，
    等於波動方程的形式被改變了。
  ・洛侖茲轉換到同一個火車系：兩個波前仍是 ±c，形式不變。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS, galilean, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V = 0.5
ts = np.linspace(0, 4, 401)


def front_speed(transform, sign):
    """把月台系的波前世界線 x = sign·t 轉到火車系，用有限差分量它在火車系的速度。"""
    tp, xp = transform(ts, sign * ts, V)
    return np.gradient(xp, tp)


# ---- 核對 ---------------------------------------------------------------------------------
g_r, g_l = front_speed(galilean, +1), front_speed(galilean, -1)
assert np.allclose(g_r, 1 - V) and np.allclose(g_l, -(1 + V))
ok(f"伽利略：右波前速度 {g_r.mean():.3f} = c − v，左波前 {g_l.mean():.3f} = −(c + v)，光速不再相同")
l_r, l_l = front_speed(lorentz, +1), front_speed(lorentz, -1)
assert np.allclose(l_r, 1) and np.allclose(l_l, -1)
ok(f"洛侖茲：右波前速度 {l_r.mean():.3f}、左波前 {l_l.mean():.3f}，仍是 ±c")
# 另一種方法：直接代公式 (u − v)/(1 − uv)
for u in (1, -1):
    assert np.isclose((u - V) / (1 - u * V), u)
ok("相對論速度合成 (u − v)/(1 − uv) 對 u = ±c 也給出 ±c，兩種算法一致")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True)
title(fig, "同一個光脈衝，三種描述", f"火車以 v = {V}c 前進；伽利略轉換讓左右光速不同，洛侖茲轉換保持 ±c")
FRAMES = 60
T_MAX = 3.0
rows = [("月台系（靜止）", None), ("火車系・伽利略轉換", galilean), ("火車系・洛侖茲轉換", lorentz)]


def fronts_at(transform, tau):
    """在某一系的時刻 tau，兩個波前的位置。"""
    if transform is None:
        return -tau, tau
    if transform is galilean:
        return -(1 + V) * tau, (1 - V) * tau
    return -tau, tau                        # 洛侖茲：仍是 ±c


def update(k):
    tau = T_MAX * k / (FRAMES - 1)
    for ax, (name, tr) in zip(axes, rows):
        ax.cla()
        xl, xr = fronts_at(tr, tau)
        ax.axvspan(xl, xr, color=COLORS[3], alpha=0.12)
        ax.plot([xl, xr], [0, 0], "o", color=ACCENT, ms=11)
        ax.axvline(0, color=GREY, ls=":", lw=1)
        speed_l = abs(xl) / tau if tau > 0 else 0
        speed_r = abs(xr) / tau if tau > 0 else 0
        ax.text(xl, 0.45, f"← {speed_l:.2f}c" if tau > 0 else "", ha="center", fontsize=10, color=COLORS[2])
        ax.text(xr, 0.45, f"{speed_r:.2f}c →" if tau > 0 else "", ha="center", fontsize=10, color=COLORS[2])
        ax.set_ylim(-0.8, 1.0)
        ax.set_yticks([])
        ax.set_xlim(-5, 5)
        ax.set_title(name, fontsize=11, loc="left")
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("位置（光秒）")
    axes[0].text(4.9, -0.6, f"各系自己的時間 = {tau:.2f} s", ha="right", fontsize=10, color="#444444")
    fig.subplots_adjust(top=0.84, hspace=0.45)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
