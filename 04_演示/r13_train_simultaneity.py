"""r13 同時性的相對性：火車中點同時射出兩道光。

對應第三版逐字稿 08〈同時性的相對性：火車思想實驗〉[00:24:09]–[00:26:45]：火車上的人站在正中間，
向左右各射出一道光。火車上看，兩道光同時打到車頭與車尾；月台上看，車頭在逃走、車尾在靠近，
所以光先打到車尾、後打到車頭。講者列式 (c − v)Δt = L/2 與 (c + v)Δt = L/2。

與講者說法的差別：講者直接把 L/2 當成月台系裡中點到車頭的距離。正確的相對論裡，
火車在月台系的長度要縮短成 L/γ，所以
    t_尾 = (L/2γ)/(c + v)，  t_頭 = (L/2γ)/(c − v)。
本演示用正確的式子，並在圖上並列講者版本的數字；兩者的結論（車尾先到、車頭後到）相同。
最後用洛侖茲轉換把這兩個事件換回火車系，確認它們在火車系確實同時（都是 t′ = L/2c）。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS, gamma, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V, L = 0.6, 2.0                     # 火車速度（c 為單位）、火車的固有長度（光秒）
G = gamma(V)
half = L / (2 * G)                  # 月台系裡中點到車頭（或車尾）的距離
t_tail = half / (1 + V)
t_head = half / (1 - V)
t_tail_speaker = (L / 2) / (1 + V)
t_head_speaker = (L / 2) / (1 - V)

# ---- 核對 ---------------------------------------------------------------------------------
# 方法一：解析式；方法二：逐步模擬找光追上車頭／遇到車尾的時刻
ts = np.linspace(0, 3, 300001)
hit_head = ts[np.argmax(ts >= half + V * ts)]
hit_tail = ts[np.argmax(-ts <= -half + V * ts)]
assert np.isclose(hit_head, t_head, atol=2e-5) and np.isclose(hit_tail, t_tail, atol=2e-5)
ok(f"月台系：光到車尾 t = {t_tail:.4f} s、到車頭 t = {t_head:.4f} s（解析式與逐步模擬一致）")
ev_tail = (t_tail, -t_tail)
ev_head = (t_head, t_head)
tp_tail, xp_tail = lorentz(*ev_tail, V)
tp_head, xp_head = lorentz(*ev_head, V)
assert np.isclose(tp_tail, tp_head) and np.isclose(tp_tail, L / 2)
ok(f"換回火車系：兩事件的 t′ 都是 {tp_tail:.4f} s = L/2c，在火車上確實同時")
assert np.isclose(xp_tail, -L / 2) and np.isclose(xp_head, L / 2)
ok("換回火車系：兩事件正好在車尾 −L/2 與車頭 +L/2")
assert t_tail < t_head and t_tail_speaker < t_head_speaker
ok(f"講者版本（不縮短）：t_尾 = {t_tail_speaker:.4f}、t_頭 = {t_head_speaker:.4f}，同樣是車尾先到")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6))
title(fig, "同時性是相對的：火車中點射出兩道光", f"v = {V}c，γ = {G:.2f}；火車上兩道光同時到頭尾，月台上車尾先到、車頭後到")
FRAMES = 70
T_END = t_head * 1.08


def draw_train(ax, center, length, color):
    ax.add_patch(plt.Rectangle((center - length / 2, -0.25), length, 0.5, fc=color, alpha=0.2, ec=color, lw=2))
    ax.plot([center], [0], "^", color="k", ms=8)


def update(k):
    t = T_END * k / (FRAMES - 1)
    for ax in axes:
        ax.cla()
    # 上：火車系（火車不動，長度 L）
    ax = axes[0]
    tt = t * (L / 2) / t_head            # 播放速度：兩列在最後一格同時抵達終點，方便並排比較
    draw_train(ax, 0, L, COLORS[0])
    xl, xr = -min(tt, L / 2), min(tt, L / 2)
    ax.plot([xl, xr], [0, 0], "o", color=ACCENT, ms=10)
    if tt >= L / 2:
        ax.text(0, 0.45, f"t′ = {L / 2:.2f} s：同時打到車頭與車尾", ha="center", fontsize=11, color=COLORS[2])
    ax.set_xlim(-2.4, 4.2); ax.set_ylim(-0.6, 0.8); ax.set_yticks([])
    ax.set_title(f"火車系（火車靜止，長 L = {L}）　t′ = {tt:.2f} s", fontsize=11, loc="left")
    # 下：月台系（火車以 v 前進，長度 L/γ）
    ax = axes[1]
    center = V * t
    draw_train(ax, center, L / G, COLORS[1])
    xr = t if t < t_head else t_head
    xl = -t if t < t_tail else -t_tail
    ax.plot([xl, xr], [0, 0], "o", color=ACCENT, ms=10)
    if t >= t_tail:
        ax.plot([-t_tail], [0], "x", color=COLORS[2], ms=14, mew=3)
        ax.text(-t_tail, 0.45, f"車尾 t = {t_tail:.2f}", ha="center", fontsize=10, color=COLORS[2])
    if t >= t_head:
        ax.plot([t_head], [0], "x", color=COLORS[2], ms=14, mew=3)
        ax.text(t_head, 0.45, f"車頭 t = {t_head:.2f}", ha="center", fontsize=10, color=COLORS[2])
    ax.set_xlim(-2.4, 4.2); ax.set_ylim(-0.6, 0.8); ax.set_yticks([])
    ax.set_xlabel("位置（光秒）")
    ax.set_title(f"月台系（火車以 v 前進，長 L/γ = {L / G:.2f}）　t = {t:.2f} s", fontsize=11, loc="left")
    fig.subplots_adjust(top=0.84, hspace=0.55, bottom=0.12)


fig.text(0.99, 0.01, f"講者版本（不縮短 L）：車尾 {t_tail_speaker:.2f} s、車頭 {t_head_speaker:.2f} s；結論相同", ha="right",
         fontsize=9, color=GREY)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
