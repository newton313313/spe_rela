"""r04 Michelson–Morley 干涉儀：以太說預測條紋會移動，實驗卻沒有。

對應逐字稿 02 Michelson–Morley 實驗與伽利略轉換 [00:06:26]–[00:07:35]：
兩道光沿兩條臂來回後合在一起，產生干涉條紋。若有以太風，順風臂與橫向臂的往返時間不同，
把整台儀器轉一圈，條紋應該跟著來回移動；Michelson 和 Morley 卻「沒有任何的干涉條紋」移動。

以太說的往返時間（臂長 L、與以太風夾角 θ、c = 1）：
    t(θ) = 2L √(1 − v² sin²θ) / (1 − v²)，θ = 0 是順風臂 2L/(1 − v²)，θ = 90° 是橫向臂 2L/√(1 − v²)。
條紋移動 N(θ) = c [t(θ) − t(θ + 90°)] / λ ≈ (L v²/λ) cos 2θ。
用 1887 年的數字（L = 11 m、λ = 590 nm、地球軌道速度 v = 30 km/s，v/c = 10⁻⁴），
轉 90° 預期移動約 0.37 條；實驗看到的小於 0.01 條（約預期的 1/40）。

（講者描述的是光往 z 方向被以太風吹歪的變體；這裡畫的是原始的兩臂垂直設計，物理相同。）

核對：
1. t(θ) 公式 = 在以太系中直接解「光追上移動中的鏡子、再回到移動中的分光鏡」的方程（brentq 求根），v = 0.3、多個角度。
2. 真實參數下精確的 ΔN = 一階近似 2Lv²/λ。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402


def t_formula(L, v, th):
    return 2 * L * np.sqrt(1 - v ** 2 * np.sin(th) ** 2) / (1 - v ** 2)


def t_ether_frame(arm, v):
    """以太系中：儀器以 v 沿 +x 運動，臂向量 arm（儀器上量）。求光去回的總時間（c = 1）。"""
    arm = np.asarray(arm, float)
    out = lambda t: np.hypot(arm[0] + v * t, arm[1]) - t          # 追上鏡子
    t1 = brentq(out, 0, 100)
    back = lambda t: np.hypot(v * t - arm[0], -arm[1]) - t          # 鏡子 → 分光鏡（各自以 v 前進）
    t2 = brentq(back, 0, 100)
    return t1 + t2


for th in np.linspace(0, np.pi, 13):
    a = t_formula(1.0, 0.3, th)
    b = t_ether_frame((np.cos(th), np.sin(th)), 0.3)
    assert abs(a - b) < 1e-10, (th, a, b)
ok("往返時間公式 = 以太系中直接求根（v = 0.3c，13 個角度）")

L_m, lam, beta = 11.0, 590e-9, 1e-4
N = lambda th: (t_formula(L_m, beta, th) - t_formula(L_m, beta, th + np.pi / 2)) / lam   # c·Δt/λ，c 已併入 L 的單位
dN = N(0.0) - N(np.pi / 2)
assert abs(dN - 2 * L_m * beta ** 2 / lam) / dN < 1e-3, dN
ok(f"1887 年參數：轉 90° 預期條紋移動 {dN:.3f} 條（一階近似 2Lv²/λ = {2 * L_m * beta ** 2 / lam:.3f}）")
OBS = 0.01

frames = 72
ths = np.linspace(0, 2 * np.pi, frames, endpoint=False)
fig = plt.figure(figsize=(9.5, 5.2))
title(fig, "Michelson–Morley：以太說預測條紋會隨轉動移動", "L = 11 m，λ = 590 nm，v/c = 10⁻⁴（地球軌道速度）；以太風由右往左吹")
ax = fig.add_axes([0.02, 0.05, 0.42, 0.78])
ax_f = fig.add_axes([0.52, 0.56, 0.44, 0.24])
ax_c = fig.add_axes([0.55, 0.1, 0.41, 0.32])
xs = np.linspace(-2, 2, 400)


def update(k):
    th = ths[k]
    ax.cla()
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    for yy in np.linspace(-1.4, 1.4, 6):
        ax.annotate("", xy=(-1.55, yy), xytext=(-1.0, yy), arrowprops=dict(arrowstyle="->", color=COLORS[3], alpha=0.35))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    arm1, arm2 = R @ [1.1, 0], R @ [0, 1.1]
    ax.plot([0, arm1[0]], [0, arm1[1]], color=COLORS[0], lw=4)
    ax.plot([0, arm2[0]], [0, arm2[1]], color=COLORS[1], lw=4)
    for p, col in ((arm1, COLORS[0]), (arm2, COLORS[1])):
        ax.plot(*p, "s", ms=11, color=col)
    ax.plot(0, 0, "D", ms=10, color=ACCENT)
    ax.text(0, -1.5, f"儀器轉了 {np.degrees(th):5.1f}°", ha="center", fontsize=11)
    ax.text(arm1[0] * 1.15, arm1[1] * 1.15 + 0.05, "臂 1", color=COLORS[0], ha="center", fontsize=10)
    ax.text(arm2[0] * 1.15, arm2[1] * 1.15 + 0.05, "臂 2", color=COLORS[1], ha="center", fontsize=10)
    ax_f.cla()
    shift = N(th) - N(0.0)
    ax_f.imshow([np.cos(np.pi * (xs - shift)) ** 2], extent=(-2, 2, 0.55, 1), aspect="auto", cmap="Greys_r")
    ax_f.imshow([np.cos(np.pi * xs) ** 2], extent=(-2, 2, 0, 0.45), aspect="auto", cmap="Greys_r")
    ax_f.axvline(shift, ymin=0.55, ymax=1, color=COLORS[2], lw=2)
    ax_f.axvline(0, ymin=0, ymax=0.45, color=COLORS[1], lw=2)
    ax_f.set_ylim(0, 1)
    ax_f.set_xlim(-2, 2)
    ax_f.set_yticks([0.22, 0.78])
    ax_f.set_yticklabels(["實驗結果", "以太預測"], fontsize=9)
    ax_f.set_xlabel("條紋位置（以條紋間距為單位）", fontsize=9)
    ax_f.grid(False)
    ax_c.cla()
    tt = np.linspace(0, 2 * np.pi, 300)
    ax_c.plot(np.degrees(tt), [N(t) - N(0.0) for t in tt], color=COLORS[2], lw=2, label="以太說的預測")
    ax_c.axhspan(-OBS, OBS, color=COLORS[1], alpha=0.35, label="實驗：小於 0.01 條")
    ax_c.plot(np.degrees(th), shift, "o", color=COLORS[2], ms=8)
    ax_c.set_xlim(0, 360)
    ax_c.set_ylim(-0.45, 0.1)
    ax_c.set_xticks([0, 90, 180, 270, 360])
    ax_c.set_xlabel("轉動角度（度）", fontsize=9)
    ax_c.set_ylabel("條紋移動（條）", fontsize=9)
    ax_c.legend(fontsize=8, loc="lower right")


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
