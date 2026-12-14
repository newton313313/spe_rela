"""r18 光鐘：移動的時鐘走得比較慢。

對應逐字稿第 11 節〈時間膨脹與時鐘讀數〉[00:34:03]–[00:35:37]：
「與其說時間變慢，其實更好的說法是時鐘走慢。」

光鐘是兩面相距 h 的鏡子，光上下跑一趟算一次滴答。靜止時週期 T₀ = 2h（c = 1）。
同一個光鐘以速度 v 向右移動時，在月台上看光走斜線；光速不變，斜邊較長，
由畢氏定理 (cT/2)² = h² + (vT/2)²，週期 T = 2h/√(1 − v²) = γT₀。
程式另外一步一步追蹤光子在兩面鏡子間的反彈，量出週期，與 γT₀ 比對。

講者說「我們定義 gamma 小於 1 是一個縮減率」：通常定義 γ = 1/√(1 − v²) ≥ 1，
他說的小於 1 的縮減率其實是 1/γ（移動的鐘相對讀數的比例）。本演示用標準定義。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, gamma  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

H, V = 1.0, 0.6
T0 = 2 * H
G = float(gamma(V))
T_pyth = 2 * np.sqrt(H ** 2 / (1 - V ** 2))
assert np.isclose(T_pyth, G * T0)
ok(f"畢氏定理：v = {V} 時週期 T = {T_pyth:.4f} = γT₀ = {G:.4f} × {T0}")


def trace(v, t_end, dt=1e-4):
    """在月台系追蹤光子：水平速度跟著鏡子 v，總速率 1，碰到上下鏡面反彈。回傳每次回到下鏡的時刻。"""
    vy = np.sqrt(1 - v * v)
    y, t, s, hits = 0.0, 0.0, 1, []
    while t < t_end:
        y += s * vy * dt
        t += dt
        if y >= H:
            y, s = 2 * H - y, -1
        elif y <= 0:
            y, s = -y, 1
            hits.append(t)
    return np.array(hits)


hits = trace(V, 5 * T_pyth)
T_num = np.diff(np.r_[0, hits]).mean()
assert abs(T_num - G * T0) < 1e-3, T_num
ok(f"數值追蹤光子：移動光鐘的平均週期 {T_num:.4f}，與 γT₀ 相差 {abs(T_num - G * T0):.1e}")
assert abs(np.diff(np.r_[0, trace(0.0, 3 * T0)]).mean() - T0) < 1e-3
ok("同樣的追蹤程式在 v = 0 時給出 T₀ = 2h")

# ---- 動畫 ---------------------------------------------------------------------------------
F, TMAX = 80, 4 * G * T0
ts = np.linspace(0, TMAX, F)


def photon_y(t, period):
    ph = (t % period) / period
    return H * (2 * ph if ph < 0.5 else 2 - 2 * ph)


fig, ax = plt.subplots(figsize=(11, 4.6))
title(fig, "光鐘：移動的時鐘走得比較慢", f"光速不變，移動光鐘的光走斜線，週期變成 γT₀（v = {V}c，γ = {G:.2f}）")
fig.subplots_adjust(top=0.80)


def update(k):
    ax.cla()
    t = ts[k]
    # 靜止光鐘
    x0 = 0.6
    ax.plot([x0 - 0.25, x0 + 0.25], [0, 0], color=GREY, lw=4)
    ax.plot([x0 - 0.25, x0 + 0.25], [H, H], color=GREY, lw=4)
    ax.plot(x0, photon_y(t, T0), "o", color=COLORS[0], ms=10)
    ax.text(x0, -0.32, f"靜止的鐘\n滴答 {int(t // T0)} 次", ha="center", va="top", color=COLORS[0])
    # 移動光鐘與光的斜線路徑
    xm = 2.0 + V * t
    ax.plot([xm - 0.25, xm + 0.25], [0, 0], color=GREY, lw=4)
    ax.plot([xm - 0.25, xm + 0.25], [H, H], color=GREY, lw=4)
    tt = np.linspace(0, t, 300)
    ax.plot(2.0 + V * tt, [photon_y(s, G * T0) for s in tt], color=COLORS[2], lw=1.2, alpha=0.6)
    ax.plot(xm, photon_y(t, G * T0), "o", color=COLORS[2], ms=10)
    ax.text(xm, -0.32, f"移動的鐘\n滴答 {int(t // (G * T0))} 次", ha="center", va="top", color=COLORS[2])
    ax.annotate("", xy=(xm + 0.45, 0.5), xytext=(xm + 0.15, 0.5), arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2))
    ax.text(8.9, 1.45, f"月台時間 t = {t:.2f}", ha="right", fontsize=11)
    ax.text(8.9, 1.25, f"每次滴答：T₀ = {T0:.1f}　vs　γT₀ = {G * T0:.2f}", ha="right", fontsize=10, color=GREY)
    ax.set(xlim=(0, 9.1), ylim=(-0.9, 1.6), xticks=[], yticks=[])
    ax.set_aspect("equal")
    ax.grid(False)


save_gif(fig, update, F, script_file=__file__, fps=10)
