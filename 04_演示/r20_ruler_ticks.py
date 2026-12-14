"""r20 尺的刻度縮短：月台的尺與火車上的尺在「0 對 0」的快照裡比對。

對應逐字稿第 12 節〈長度收縮、橫向尺度與空間對稱性〉[00:37:09]–[00:38:07]：
「你確實可以看到說刻度 3，原本是在 2 的地方，往內縮，縮短了。那這個時候是來自於它 0 對 0 的時候的事件快照。」

火車以 v = 0.6c 向右；火車尺上刻度 k 的世界線在火車系是 x' = k。
月台在 t = 0（兩把尺的 0 對齊的那一刻）拍快照：用洛侖茲反轉換找出每條刻度世界線上 t = 0 的事件，
它在月台的位置是 k/γ。v = 0.6 時 γ = 1.25，刻度 3 落在月台尺的 2.4。
講者強調「沒有脫離於尺的空間」，所以這裡說的是「尺的刻度縮短」，不說空間縮短。
"""
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, gamma, inverse_lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V = 0.6
G = float(gamma(V))
ticks = np.arange(0, 7)


def platform_pos_at(t, k):
    """火車刻度 k 的世界線（x' = k，參數 t'）上，月台時間為 t 的事件之月台位置。"""
    tp = brentq(lambda s: inverse_lorentz(s, k, V)[0] - t, -50, 50)
    return inverse_lorentz(tp, k, V)[1]


x_snap = np.array([platform_pos_at(0.0, k) for k in ticks])
assert np.allclose(x_snap, ticks / G)
ok(f"洛侖茲反轉換求根：t = 0 快照裡火車刻度 k 在月台位置 k/γ（γ = {G}）")
assert np.isclose(x_snap[3], 2.4)
ok("刻度 3 落在月台尺的 2.4，和講者說的「刻度 3 縮到 2 附近」一致")
assert np.isclose(platform_pos_at(1.0, 3) - platform_pos_at(1.0, 0), 3 / G)
ok("換一個快照時刻 t = 1，刻度間距仍是 1/γ（縮短與時刻無關）")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 70
ts = np.r_[np.linspace(-4.0, 0.0, 40), np.zeros(10), np.linspace(0.0, 2.0, 20)]
fig, ax = plt.subplots(figsize=(11, 4.6))
title(fig, "是尺的刻度縮短：0 對 0 的事件快照", f"火車以 v = {V}c 向右；月台在 t = 0 拍照比對兩把尺（γ = {G}）")
fig.subplots_adjust(top=0.76, bottom=0.08)


def update(k):
    ax.cla()
    t = ts[k]
    for j in range(0, 10):                              # 月台尺（靜止）
        ax.plot([j, j], [0, 0.35], color=COLORS[0], lw=2)
        ax.text(j, -0.1, str(j), ha="center", va="top", color=COLORS[0])
    ax.plot([-1, 10], [0, 0], color=COLORS[0], lw=3)
    xs = np.array([platform_pos_at(t, j) for j in ticks])
    ax.plot([xs[0], xs[-1]], [0.9, 0.9], color=COLORS[2], lw=3)
    for j, x in zip(ticks, xs):
        ax.plot([x, x], [0.9, 0.55], color=COLORS[2], lw=2)
        ax.text(x, 1.0, str(j), ha="center", va="bottom", color=COLORS[2], fontweight="bold" if j == 3 else None, clip_on=True)
    ax.text(-0.9, 0.18, "月台的尺", color=COLORS[0], va="center")
    ax.text(-0.9, 0.75, "火車的尺 →", color=COLORS[2], va="center")
    if abs(t) < 1e-9:
        ax.axvline(xs[3], color=ACCENT, ls="--")
        ax.text(xs[3] + 0.1, 0.45, f"刻度 3 落在 {xs[3]:.1f}", color=ACCENT, fontsize=12)
        ax.text(9.8, 1.35, "快照：t = 0，兩把尺的 0 對齊", ha="right", color=ACCENT)
    else:
        ax.text(9.8, 1.35, f"月台時間 t = {t:+.2f}", ha="right")
    ax.set(xlim=(-1.2, 10), ylim=(-0.6, 1.6), xticks=[], yticks=[])
    ax.grid(False)


save_gif(fig, update, F, script_file=__file__, fps=10)
