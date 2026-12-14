"""r15 事件快照：時間只負責把事件排先後、區隔開。

對應第三版逐字稿 09〈時間的定義與事件快照〉[00:29:52]–[00:31:55]：講者把時間定義為時鐘的讀數，
並引入他自己發明的「事件快照（snapshot）」：一個人在火車上沿著尺跑，跑到某個刻度時外面的人拍一張照，
照片裡是整個宇宙「同時」的樣子。時間的絕對讀數沒有意義，0 秒或 100 秒都一樣，有意義的只有先後順序；
例如他從刻度 0 出發、跑到刻度 3 時心臟病發，這兩個事件由不同的時間讀數區隔開來。

演示：
  上排：同一個人沿尺跑（速度 0.5，c = 1），用兩個起點不同的時鐘（從 0 秒或 100 秒開始）記錄
        「出發」與「到刻度 3」兩個事件；讀數不同，但兩事件的時間差都是 6 秒。
  下排：時空圖上的「快照」是一條同時線。月台系的快照是水平線；以速度 0.5 運動的火車系的快照是
        斜率 0.5 的斜線。掃過快照時，兩個系在同一刻「拍到」的事件不同。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS, inverse_lorentz, lorentz  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

U = 0.5                             # 奔跑速度（c 為單位）
MARK = 3.0                          # 刻度 3（光秒）
T_EVENT = MARK / U                  # 到刻度 3 的時刻：6 秒
OFFSETS = (0.0, 100.0)
VF = 0.5                            # 第二個慣性系（火車）的速度
events = np.array([[0.0, 0.0], [T_EVENT, MARK], [2.0, -2.5], [4.0, 4.5], [3.0, 0.5]])  # (t, x)
names = ["出發", "到刻度 3", "事件 a", "事件 b", "事件 c"]

# ---- 核對 ---------------------------------------------------------------------------------
diffs = [(off + T_EVENT) - (off + 0.0) for off in OFFSETS]
assert np.allclose(diffs, T_EVENT)
ok(f"時鐘從 0 秒或 100 秒開始，兩事件的讀數差都是 {T_EVENT:.0f} 秒：起點沒有意義")
assert np.isclose(U * T_EVENT, MARK)
ok("以速度 0.5 跑 6 秒正好到刻度 3")
for tp0 in (-1.0, 0.5, 2.0):
    xp = np.linspace(-4, 4, 9)
    t, x = inverse_lorentz(np.full_like(xp, tp0), xp, VF)
    assert np.allclose(lorentz(t, x, VF)[0], tp0)
    assert np.allclose(np.diff(t) / np.diff(x), VF)
ok("火車系的快照（t′ = 常數）是斜率 0.5 的直線，線上的點換回火車系 t′ 都相同")

# ---- 動畫 ---------------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 6.4))
ax = fig.add_axes([0.07, 0.58, 0.88, 0.22])
bx = fig.add_axes([0.07, 0.08, 0.40, 0.42])
cx = fig.add_axes([0.55, 0.08, 0.40, 0.42])
title(fig, "事件快照：時間把事件排先後、區隔開", "上：起點不同的兩個時鐘，事件時間差相同；下：月台系與火車系的快照（同時線）不同")
FRAMES = 72
TS = np.linspace(-1, 7, FRAMES)


def update(k):
    t = TS[k]
    ax.cla(); bx.cla(); cx.cla()
    # 上排：尺與跑者
    tr = min(max(t, 0), T_EVENT)
    for m in range(0, 6):
        ax.plot([m, m], [0, 0.25], color="k", lw=1)
        ax.text(m, -0.35, str(m), ha="center", fontsize=9)
    ax.plot([-0.2, 5.2], [0, 0], color="k", lw=2)
    ax.plot([U * tr], [0.55], "o", color=COLORS[2], ms=12)
    if t >= T_EVENT:
        ax.text(MARK, 0.95, "到刻度 3（事件）", ha="center", fontsize=10, color=COLORS[2])
    for i, off in enumerate(OFFSETS):
        ax.text(5.6, 0.75 - 0.55 * i, f"時鐘 {i + 1}（從 {off:.0f} 秒起）讀數 {off + tr:6.1f} 秒　事件差 {tr:.1f} 秒",
                fontsize=10, color=COLORS[i])
    ax.set_xlim(-0.5, 12.5); ax.set_ylim(-0.6, 1.2); ax.axis("off")
    # 下排：兩個系的快照
    for axx, is_train in ((bx, False), (cx, True)):
        xs = np.linspace(-5, 5, 100)
        if is_train:
            line_t = inverse_lorentz(np.full_like(xs, t), xs, VF)
            axx.plot(line_t[1], line_t[0], color=COLORS[1], lw=2.5, label=f"快照 t′ = {t:.1f}")
            inside = np.abs(lorentz(events[:, 0], events[:, 1], VF)[0] - t) < 0.25
            name = f"火車系（v = {VF}c）的快照"
        else:
            axx.axhline(t, color=COLORS[0], lw=2.5, label=f"快照 t = {t:.1f}")
            inside = np.abs(events[:, 0] - t) < 0.25
            name = "月台系的快照"
        axx.plot([-5, 5], [-5, 5], color="#E6B800", lw=1); axx.plot([-5, 5], [5, -5], color="#E6B800", lw=1)
        xs_run = np.linspace(0, T_EVENT, 20)
        axx.plot(U * xs_run, xs_run, color=COLORS[2], lw=1.5, alpha=0.6)
        for (te, xe), nm, hit in zip(events, names, inside):
            axx.plot(xe, te, "o", ms=11 if hit else 7, color=ACCENT if hit else GREY)
            axx.text(xe + 0.2, te + 0.2, nm, fontsize=8, color=ACCENT if hit else GREY)
        axx.set_xlim(-4, 5.5); axx.set_ylim(-1, 7.5)
        axx.set_xlabel("x（月台座標）"); axx.set_ylabel("t（月台座標）")
        axx.set_title(name, fontsize=10)
        axx.legend(fontsize=8, loc="upper left")


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=9)
