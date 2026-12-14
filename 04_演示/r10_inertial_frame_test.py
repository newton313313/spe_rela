"""r10 怎麼判斷誰是慣性系：只看運動分不出來，看懸吊的小球就分得出來。

對應第三版逐字稿 05〈雙生子悖論與慣性參考系〉[00:16:52]–[00:18:34]：月台上的人看到火車以加速度 a
跑，並不能直接判斷月台是慣性、火車不是，因為也可能整個月台以加速度 a 往後跑。講者的判準是：
沒有任何「找不到力源」的力（他把這種力都叫重力）的座標系，才是慣性系。

演示兩種情況：
  情況 A：月台是慣性系，火車以 a 向前加速。
  情況 B：火車是慣性系，月台以 a 向後加速。
兩種情況裡「火車相對月台」的運動完全一樣（相對位移 ½at²），但掛在加速那一方的小球會偏斜，
偏角 tanθ = a/g；掛在慣性系裡的小球保持鉛直。所以加速度計分得出誰在加速。
（偏斜的方向：小球朝加速度的反方向偏。）
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

A, G, LEN = 2.0, 9.8, 1.0          # 加速度、重力（m/s²）、擺長（m）
THETA = np.arctan(A / G)


def settle_angle(a, g=G, L=LEN, damping=3.0, t_end=40.0, dt=1e-3):
    """在以加速度 a 前進的車廂裡積分阻尼單擺，看它最後停在哪個角度（θ>0 表示朝後偏）。"""
    th, om = 0.0, 0.0
    for _ in range(int(t_end / dt)):
        # 車廂座標系：慣性力 −a（向後）加上重力，切向分量給出角加速度
        alpha = (-g * np.sin(th) + a * np.cos(th)) / L - damping * om
        om += alpha * dt
        th += om * dt
    return th


# ---- 核對 ---------------------------------------------------------------------------------
th_sim = settle_angle(A)
assert np.isclose(th_sim, THETA, atol=1e-4)
ok(f"阻尼單擺數值積分停在 {np.degrees(th_sim):.3f}°，等於 arctan(a/g) = {np.degrees(THETA):.3f}°")
assert np.isclose(settle_angle(0.0), 0.0, atol=1e-9)
ok("慣性系裡（a = 0）的小球保持鉛直")
ts = np.linspace(0, 3, 61)
rel_A = 0.5 * A * ts ** 2 - 0.0                 # 情況 A：火車 +½at²，月台 0
rel_B = 0.0 - (-0.5 * A * ts ** 2)              # 情況 B：火車 0，月台 −½at²
assert np.allclose(rel_A, rel_B)
ok("兩種情況裡火車相對月台的位移都是 ½at²：只看相對運動分不出誰在加速")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
title(fig, "誰才是慣性系？看懸吊的小球", f"相對運動完全相同（½at²），但只有真正加速的一方小球會偏斜 tanθ = a/g（a = {A} m/s²，θ = {np.degrees(THETA):.1f}°）")
FRAMES = 60
T_END = 2.0


def draw_car(ax, x0, y0, w, h, color, label):
    ax.add_patch(plt.Rectangle((x0, y0), w, h, fc=color, ec="k", alpha=0.25, lw=1.5))
    ax.text(x0 + w / 2, y0 + h + 0.12, label, ha="center", fontsize=10)


def draw_pendulum(ax, px, py, theta, color):
    bx_, by_ = px - LEN * 0.9 * np.sin(theta), py - LEN * 0.9 * np.cos(theta)
    ax.plot([px, bx_], [py, by_], color="k", lw=1.5)
    ax.plot([bx_], [by_], "o", color=color, ms=12)
    ax.plot([px, px], [py, py - 0.9], color=GREY, ls=":", lw=1)


def update(k):
    t = T_END * k / (FRAMES - 1)
    d = 0.5 * A * t ** 2
    for ax, case in zip(axes, "AB"):
        ax.cla()
        # plat_x：月台方塊的右緣；train_x：火車方塊的左緣；兩者的距離就是相對位移 + 0.5
        if case == "A":
            plat_x, train_x = 0.0, 0.5 + d
            th_plat, th_train = 0.0, THETA
            head = "情況 A：月台是慣性系，火車向前加速"
        else:
            plat_x, train_x = -d, 0.5
            th_plat, th_train = -THETA, 0.0           # 月台向後（−x）加速，小球朝前（+x）偏
            head = "情況 B：火車是慣性系，月台向後加速"
        draw_car(ax, plat_x - 3.0, 0.0, 3.0, 1.6, COLORS[1], "月台")
        draw_car(ax, train_x, 0.0, 3.0, 1.6, COLORS[0], "火車")
        draw_pendulum(ax, plat_x - 1.5, 1.55, th_plat, COLORS[1])
        draw_pendulum(ax, train_x + 1.5, 1.55, th_train, COLORS[0])
        if th_train or th_plat:
            px = train_x + 1.5 if th_train else plat_x - 1.5
            ax.text(px + 0.35, 1.0, f"{np.degrees(THETA):.1f}°", fontsize=10, color=COLORS[2])
        ax.annotate("", (train_x, -0.3), (plat_x, -0.3), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.5))
        ax.text((train_x + plat_x) / 2, -0.75, f"相對距離增加 {d:.2f} m", ha="center", color=ACCENT, fontsize=10)
        ax.set_xlim(-7.5, 8.0)
        ax.set_ylim(-1.0, 2.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(head, fontsize=11, loc="left")
    bottom.set_text(f"t = {t:.2f} s　　兩列的相對位移完全相同；偏斜的小球指出誰在加速（受到找不到力源的力）")
    fig.subplots_adjust(top=0.84, bottom=0.08, hspace=0.25)


bottom = fig.text(0.5, 0.02, "", ha="center", fontsize=10, color="#333333")


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
