"""r24 什麼是絕對的：座標會變，時空間隔不變。

對應逐字稿第 13 節〈課程總結：相對與不變〉[00:44:32]–[00:45:08]：
「相對論裡面還有絕對論……你明白了在相對論之中什麼是絕對的，我們才能知道說相對論中什麼是相對的。」

同一個事件在不同速度 v 的慣性系中有不同的座標 (t', x')：時間、位置、同時性都是相對的。
但 s² = t² − x²（c = 1）在所有慣性系都相同，事件只會沿著雙曲線 t² − x² = s² 滑動。
講者說「絕對的是物理定律的形式」；s² 不變正是洛侖茲轉換保持定律形式的結果之一。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS, interval, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

rng = np.random.default_rng(7)
ev = rng.uniform(-3, 3, (500, 2))
for v in np.linspace(-0.95, 0.95, 39):
    tp, xp = lorentz(ev[:, 0], ev[:, 1], v)
    assert np.allclose(interval(tp, xp), interval(ev[:, 0], ev[:, 1]))
ok("500 個隨機事件 × 39 個速度：t′² − x′² 都等於 t² − x²")
EV = np.array([[2.0, 1.0], [1.5, -0.5], [0.6, 1.8]])      # 兩個類時、一個類空
S2 = interval(EV[:, 0], EV[:, 1])
assert S2[0] > 0 and S2[1] > 0 and S2[2] < 0
ok(f"選的三個事件：s² = {S2[0]:.2f}、{S2[1]:.2f}（類時）、{S2[2]:.2f}（類空）")
tp, xp = lorentz(EV[:, 0], EV[:, 1], 0.7)
assert not np.allclose(tp, EV[:, 0])
ok("座標本身會變：v = 0.7 時三個事件的 t′ 都和 t 不同")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 70
vs = 0.85 * np.sin(np.linspace(0, 2 * np.pi, F, endpoint=False))
fig, ax = plt.subplots(figsize=(7.5, 6.2))
title(fig, "座標是相對的，間隔是絕對的", "同一批事件換到速度 v 的慣性系：點會移動，但只沿著 t² − x² = 常數 的雙曲線")
fig.subplots_adjust(top=0.84)
cols = [COLORS[0], COLORS[1], COLORS[2]]


def update(k):
    ax.cla()
    v = vs[k]
    for s2, c in zip(S2, cols):
        u = np.linspace(-2.5, 2.5, 300)
        if s2 > 0:
            ax.plot(np.sqrt(s2) * np.sinh(u), np.sqrt(s2) * np.cosh(u), color=c, alpha=0.35)
        else:
            ax.plot(np.sqrt(-s2) * np.cosh(u), np.sqrt(-s2) * np.sinh(u), color=c, alpha=0.35)
    ax.plot([-4, 4], [-4, 4], color=GREY, ls=":")
    ax.plot([-4, 4], [4, -4], color=GREY, ls=":")
    tp, xp = lorentz(EV[:, 0], EV[:, 1], v)
    for j, c in enumerate(cols):
        ax.plot(xp[j], tp[j], "o", color=c, ms=11)
        ax.text(xp[j] + 0.12, tp[j] + 0.12, f"s² = {interval(tp[j], xp[j]):+.2f}", color=c, fontsize=10)
    ax.text(-3.8, 3.6, f"v = {v:+.2f}", fontsize=12, color=ACCENT)
    ax.set(xlim=(-4, 4), ylim=(-1, 4), xlabel="x′", ylabel="t′")
    ax.set_aspect("equal")


save_gif(fig, update, F, script_file=__file__, fps=10)
