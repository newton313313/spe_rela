"""r19 時鐘變慢是相互的：A 看 B 慢，B 看 A 也慢。

對應逐字稿第 11 節〈時間膨脹與時鐘讀數〉[00:36:10]：
「時鐘走慢是相對於我的時鐘……從今之後我們談論任何一個現象都必須說是誰看到的。」

Minkowski 圖（c = 1）：A 靜止，世界線是 t 軸；B 以 v 向右，世界線 x = vt。
A 的「同時」是水平線 t = 常數；B 的「同時」是斜線 t − vx = 常數。
A 的鐘讀 T 時，與它同時（A 的看法）的 B 事件，B 的鐘讀 T/γ；
B 的鐘讀 τ 時，與它同時（B 的看法）的 A 事件，A 的鐘讀 τ/γ。
兩邊都說「對方的鐘只走了我的 1/γ」，沒有矛盾，因為兩人對「同時」的定義不同。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, gamma, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V = 0.6
G = float(gamma(V))
Ts = np.linspace(0.5, 4.0, 8)
# A 的看法：A 讀 T 時，B 在 (T, vT)，B 的固有時間 = 那個事件在 B 系的 t'
tB = lorentz(Ts, V * Ts, V)[0]
assert np.allclose(tB / Ts, 1 / G)
ok(f"A 系：A 讀 T 時 B 的鐘讀 T/γ（比值 {tB[0] / Ts[0]:.4f} = 1/γ = {1 / G:.4f}）")
# B 的看法：B 讀 τ 時事件在 (γτ, γvτ)；B 的同時線 t − v x = τ/γ 與 A 的世界線 x = 0 交在 t = τ/γ
taus = Ts
evB = (G * taus, G * V * taus)
tA = evB[0] - V * evB[1]                       # B 的同時線上 x = 0 處的 t
assert np.allclose(lorentz(tA, 0 * tA, V)[0], lorentz(*evB, V)[0])   # 兩事件在 B 系同時
assert np.allclose(tA / taus, 1 / G)
ok(f"B 系：B 讀 τ 時 A 的鐘讀 τ/γ（比值 {tA[0] / taus[0]:.4f}），兩邊都看到對方慢")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 60
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
title(fig, "時鐘變慢是相互的", f"左：A 的同時線（水平）｜右：B 的同時線（斜線）｜v = {V}c，1/γ = {1 / G:.2f}")
fig.subplots_adjust(top=0.82, wspace=0.25)
TM = 5.0


def frame(ax):
    ax.plot([0, 0], [0, TM], color=COLORS[0], lw=2.5)
    ax.plot([0, V * TM], [0, TM], color=COLORS[2], lw=2.5)
    ax.plot([-1, 4], [-1, 4], color=GREY, ls=":", lw=1)
    for k in range(1, 6):
        ax.plot(0, k, "_", color=COLORS[0], ms=10, mew=2)
        ax.plot(V * G * k, G * k, "o", color=COLORS[2], ms=3)
    ax.text(0.05, TM - 0.05, "A 的世界線", color=COLORS[0], va="top")
    ax.text(V * TM - 0.05, TM - 0.05, "B 的世界線", color=COLORS[2], va="top", ha="right")
    ax.set(xlim=(-1.2, 4.2), ylim=(0, TM + 0.2), xlabel="x（A 系）", ylabel="t（A 系）")
    ax.set_aspect("equal")


def update(k):
    T = 0.4 + 3.8 * k / (F - 1)
    for ax in axes:
        ax.cla()
        frame(ax)
    a1, a2 = axes
    a1.axhline(T, color=COLORS[0], lw=1.5, alpha=0.8)
    a1.plot(0, T, "o", color=COLORS[0], ms=9)
    a1.plot(V * T, T, "o", color=COLORS[2], ms=9)
    a1.set_title(f"A 的看法：A 讀 {T:.2f}，B 讀 {T / G:.2f}", fontsize=11)
    t_on = G * T
    xs = np.linspace(-1.2, 4.2, 10)
    a2.plot(xs, t_on - V * (G * V * T) + V * xs, color=COLORS[2], lw=1.5, alpha=0.8)
    a2.plot(G * V * T, G * T, "o", color=COLORS[2], ms=9)
    a2.plot(0, T / G, "o", color=COLORS[0], ms=9)
    a2.set_title(f"B 的看法：B 讀 {T:.2f}，A 讀 {T / G:.2f}", fontsize=11)


save_gif(fig, update, F, script_file=__file__, fps=10)
