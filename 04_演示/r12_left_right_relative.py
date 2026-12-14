"""r12 什麼是相對：前後左右依觀察者而變，距離不變。

對應第三版逐字稿 07〈什麼是相對？什麼是絕對？〉[00:22:02]–[00:22:35]：講者引愛因斯坦的例子，
「我說你在我前面，可是你說我在前面」「你在我左邊，可是我覺得你在我右邊」，前後左右依賴每個人
來決定，沒有誰的觀點比較正規；但在這相對之中，卻有絕對的東西。

演示：觀察者 A 站在原點、慢慢轉身，B 站在固定位置。A 看 B 的「前方分量」和「左方分量」
隨 A 面對的方向一直改變（座標是相對的），但兩人的距離從頭到尾不變（距離是絕對的）。
右邊同時畫出第三個人 C 的觀點：同一個 B，A 說在左邊時，C 可能說在右邊。
這是相對論的類比：座標（時間、位置）依參考系而變，時空間隔不變（見 r24）。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

B = np.array([3.0, 2.0])                    # B 的位置（地面座標）
C_POS, C_FACE = np.array([5.0, -1.0]), np.pi   # C 站在別處、面向 −x


def body_coords(target, pos, face):
    """target 在「站在 pos、面向角度 face」的人眼中的（前方, 左方）分量。"""
    d = target - pos
    fwd = np.array([np.cos(face), np.sin(face)])
    left = np.array([-np.sin(face), np.cos(face)])
    return d @ fwd, d @ left


# ---- 核對 ---------------------------------------------------------------------------------
faces = np.linspace(0, 2 * np.pi, 361)
comps = np.array([body_coords(B, np.zeros(2), f) for f in faces])
dist = np.hypot(comps[:, 0], comps[:, 1])
assert np.allclose(dist, np.hypot(*B))
ok(f"A 轉一圈，看 B 的距離始終是 {np.hypot(*B):.4f}（旋轉不變量）")
assert comps[:, 0].ptp() > 7 and comps[:, 1].ptp() > 7
ok("前方、左方分量一直在變：從 +√13 到 −√13")
fa, la = body_coords(B, np.zeros(2), 0.0)
fc, lc = body_coords(B, C_POS, C_FACE)
assert la > 0 and lc < 0
ok(f"同一個 B：A（面向 +x）說 B 在左邊 {la:.1f}，C（面向 −x）說 B 在右邊 {-lc:.1f}")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
title(fig, "前後左右是相對的，距離是絕對的", "A 慢慢轉身：看 B 的前方／左方分量一直變，但 A 到 B 的距離不變")
FRAMES = 72
hist_f, hist_l = [], []


def person(ax, pos, face, color, name):
    ax.plot(*pos, "o", color=color, ms=13)
    ax.annotate("", pos + 0.9 * np.array([np.cos(face), np.sin(face)]), pos,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    ax.text(pos[0] - 0.25, pos[1] - 0.6, name, fontsize=12, color=color, fontweight="bold")


def update(k):
    face = 2 * np.pi * k / FRAMES
    f, l = body_coords(B, np.zeros(2), face)
    if k == 0:
        hist_f.clear(); hist_l.clear()
    hist_f.append(f); hist_l.append(l)
    ax.cla(); bx.cla()
    person(ax, np.zeros(2), face, COLORS[0], "A")
    person(ax, C_POS, C_FACE, COLORS[1], "C")
    ax.plot(*B, "*", color=ACCENT, ms=20)
    ax.text(B[0] + 0.25, B[1] + 0.25, "B", fontsize=12, color=ACCENT, fontweight="bold")
    ax.plot([0, B[0]], [0, B[1]], color=GREY, ls="--")
    ax.text(B[0] / 2 - 0.4, B[1] / 2 + 0.3, f"距離 {np.hypot(f, l):.3f}", fontsize=10, color=GREY)
    side = "左" if l > 0.05 else ("右" if l < -0.05 else "正前／正後")
    ax.text(-3.8, 4.3, f"A 說：B 在我{('前方' if f > 0 else '後方')} {abs(f):.2f}、{side}方 {abs(l):.2f}", fontsize=10, color=COLORS[0])
    ax.text(-3.8, 3.7, "C 說：B 在我右方（C 面向 −x）", fontsize=10, color=COLORS[1])
    ax.set_xlim(-4, 6.5); ax.set_ylim(-3, 5); ax.set_aspect("equal")
    ax.set_title("地面上的三個人", fontsize=11)
    bx.plot(hist_f, color=COLORS[0], label="A 看 B 的前方分量")
    bx.plot(hist_l, color=COLORS[2], label="A 看 B 的左方分量")
    bx.plot(np.hypot(hist_f, hist_l), color="k", lw=2.5, label="距離（不變）")
    bx.set_xlim(0, FRAMES); bx.set_ylim(-4.2, 4.6)
    bx.set_xlabel("A 轉身的進度（格）")
    bx.legend(fontsize=9, loc="lower left")
    bx.set_title("座標分量相對，距離絕對", fontsize=11)
    fig.subplots_adjust(top=0.84, wspace=0.25)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
