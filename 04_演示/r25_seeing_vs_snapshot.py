"""r25 用眼睛看 vs. 事件快照：光行時延讓移動的尺看起來變長或變短。

對應逐字稿第 14 節〈課後問答：剛體、尺與測量〉[00:47:54]–[00:48:30]：
「如果你用光去打過來再打回來，用眼睛去看的話，還要考慮光過去跟回來的時間差……
會讓你看到的東西再多一個偏移，再多一個歪斜。……這是一個假想實驗上的快照，不是依賴於視覺。」

一維情形：觀察者在原點，一根固有長度 L 的尺以 v 沿 x 軸從左邊經過他。
事件快照（狹義相對論說的長度）：L/γ。
眼睛看到的：同一刻到達眼睛的光，從較遠一端出發得較早。尺靠近時看起來是 (L/γ)/(1 − v)（變長），
遠離時是 (L/γ)/(1 + v)（變短）。程式用兩種方法算「看到的長度」：上面的公式，
以及對尺的兩端各自數值求解光的發射時間 t_e（滿足 t_e + |x(t_e)| = 觀察時刻）。
"""
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, gamma  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

L, V = 2.0, 0.6
G = float(gamma(V))
LS = L / G                                  # 快照長度
X_FRONT0 = -6.0                             # t = 0 時前端位置（月台系）


def ends(t):
    """t 時刻尺的後端、前端位置（月台系快照）。"""
    front = X_FRONT0 + V * t
    return front - LS, front


def seen(t_obs):
    """觀察時刻 t_obs 眼睛看到的後端、前端位置：解 t_e + |x(t_e)| = t_obs。"""
    out = []
    for j in range(2):
        x_of = lambda te: ends(te)[j]
        te = brentq(lambda te: te + abs(x_of(te)) - t_obs, -200, t_obs)
        out.append(x_of(te))
    return np.array(out)


# 尺完全在左邊（靠近中）與完全在右邊（遠離中）各取幾個觀察時刻
approach = [t for t in np.linspace(0, 40, 400) if seen(t)[1] < -0.05][5:15]
recede = [t for t in np.linspace(0, 40, 400) if seen(t)[0] > 0.05][5:15]
for t in approach:
    assert np.isclose(np.ptp(seen(t)), LS / (1 - V), rtol=1e-6)
ok(f"靠近時：數值求解看到的長度 = (L/γ)/(1 − v) = {LS / (1 - V):.3f}（快照長度 {LS:.3f}）")
for t in recede:
    assert np.isclose(np.ptp(seen(t)), LS / (1 + V), rtol=1e-6)
ok(f"遠離時：數值求解看到的長度 = (L/γ)/(1 + v) = {LS / (1 + V):.3f}")
assert LS / (1 - V) > L > LS > LS / (1 + V)
ok(f"靠近時看起來比固有長度 L = {L} 還長，遠離時更短：視覺不是狹義相對論說的長度")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 80
T_OBS = np.linspace(6, 28, F)
fig, ax = plt.subplots(figsize=(11, 4.8))
title(fig, "用眼睛看到的 ≠ 事件快照", f"觀察者在原點，尺以 v = {V}c 經過；快照長度 L/γ = {LS:.2f}，看到的長度因光行時延而改變")
fig.subplots_adjust(top=0.78, bottom=0.12)


def update(k):
    ax.cla()
    t = T_OBS[k]
    a, b = ends(t)
    sa, sb = seen(t)
    ax.plot([a, b], [1.0, 1.0], color=COLORS[0], lw=8, solid_capstyle="butt")
    ax.text(np.clip((a + b) / 2, -8.5, 8.5), 1.3, f"快照（月台此刻）：{b - a:.2f}", ha="center", color=COLORS[0])
    ax.plot([sa, sb], [0.0, 0.0], color=COLORS[2], lw=8, solid_capstyle="butt")
    state = "靠近中，看起來變長" if sb < 0 else ("遠離中，看起來變短" if sa > 0 else "正在經過")
    ax.text(np.clip((sa + sb) / 2, -7.5, 7.5), -0.45, f"眼睛看到：{sb - sa:.2f}（{state}）", ha="center", color=COLORS[2])
    ax.plot(0, 0.5, marker="o", color=ACCENT, ms=14)
    ax.text(0, 0.72, "眼睛", ha="center", color=ACCENT)
    ax.set(xlim=(-12, 12), ylim=(-0.9, 1.7), yticks=[], xlabel="x（月台系）")
    ax.text(11.8, 1.55, f"觀察時刻 t = {t:.1f}", ha="right")


save_gif(fig, update, F, script_file=__file__, fps=10)
