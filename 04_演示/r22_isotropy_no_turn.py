"""r22 空間各向同性：轉換不能讓速度轉彎。

對應逐字稿第 12 節〈長度收縮、橫向尺度與空間對稱性〉[00:41:17]–[00:42:40]：
「如果他真的往 y 方向 z 方向動……那是不是說那個方向是特別的？」

火車相對月台沿 x 方向運動。若轉換讓月台的人在火車看來偏離 x 軸、往某個橫向方向 φ 轉彎，
就得回答「為什麼偏向 φ 而不是別的方向」。除了運動方向 x 以外空間沒有特別方向，
所以各個 φ 的機會一樣；把所有可能的偏轉平均起來，橫向分量互相抵消，只剩沿 x 的分量。
程式核對：繞 x 軸均勻取 φ，偏轉速度的平均橫向分量解析上是 ∫cos φ dφ = 0，數值上也趨近 0。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V, TH = 0.6, np.radians(35)        # 速率、假想的偏轉角


def tilted(phi):
    """速度 v 偏離 x 軸 TH 角、橫向方向為 φ 的向量 (vx, vy, vz)。"""
    return np.array([V * np.cos(TH) + 0 * phi, V * np.sin(TH) * np.cos(phi), V * np.sin(TH) * np.sin(phi)])


phis = np.linspace(0, 2 * np.pi, 720, endpoint=False)
mean = tilted(phis).mean(axis=1)
assert np.allclose(mean[1:], 0, atol=1e-12) and np.isclose(mean[0], V * np.cos(TH))
ok(f"均勻平均所有 φ：橫向分量 {np.abs(mean[1:]).max():.1e}，只剩 x 分量 {mean[0]:.3f}")
rng = np.random.default_rng(3)
mc = tilted(rng.uniform(0, 2 * np.pi, 200000)).mean(axis=1)
assert np.abs(mc[1:]).max() < 0.005
ok(f"蒙地卡羅 20 萬個隨機 φ：平均橫向分量 {np.abs(mc[1:]).max():.4f}，趨近 0")
assert np.allclose(np.linalg.norm(tilted(phis), axis=0), V)
ok("每個偏轉方向的速率都是 v，偏轉只改方向")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 72
fig = plt.figure(figsize=(11.5, 5))
title(fig, "空間各向同性：速度不能轉彎", "若偏向某個橫向方向 φ，φ 就成了特別方向；所有 φ 一視同仁時，偏轉互相抵消")
ax = fig.add_subplot(121, projection="3d")
ax2 = fig.add_subplot(122)
fig.subplots_adjust(top=0.82, wspace=0.4)


def update(k):
    ax.cla(); ax2.cla()
    n = k + 1
    ph = np.linspace(0, 2 * np.pi * n / F, n, endpoint=False) if n > 1 else np.array([0.0])
    vecs = tilted(ph)
    for j in range(n):
        ax.plot([0, vecs[0, j]], [0, vecs[1, j]], [0, vecs[2, j]], color=COLORS[3], alpha=0.25)
    cur = tilted(np.array([2 * np.pi * k / F]))[:, 0]
    ax.plot([0, cur[0]], [0, cur[1]], [0, cur[2]], color=COLORS[2], lw=3)
    m = vecs.mean(axis=1)
    ax.plot([0, m[0]], [0, m[1]], [0, m[2]], color=ACCENT, lw=4)
    ax.plot([0, 0.8], [0, 0], [0, 0], color=GREY, ls="--")
    ax.set(xlim=(0, 0.8), ylim=(-0.4, 0.4), zlim=(-0.4, 0.4), xlabel="x（運動方向）", ylabel="y", zlabel="z")
    ax.set_title("紅：一個偏轉｜橙：到目前為止的平均", fontsize=10)
    running = [np.hypot(*tilted(ph[:j + 1]).mean(axis=1)[1:]) for j in range(n)]
    ax2.plot(np.degrees(ph), running, color=ACCENT, lw=2)
    ax2.set(xlim=(0, 360), ylim=(0, V * np.sin(TH) * 1.05), xlabel="已平均的方向 φ 範圍（度）", ylabel="平均速度的橫向大小")
    ax2.set_title("平均完一整圈，橫向分量歸零", fontsize=11)


save_gif(fig, update, F, script_file=__file__, fps=10)
