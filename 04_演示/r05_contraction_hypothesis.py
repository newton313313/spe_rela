"""r05 收縮假說：順風方向的臂縮短 √(1 − v²/c²)，條紋就不動了。

對應逐字稿 02 Michelson–Morley 實驗與伽利略轉換 [00:07:35]：
實驗沒有看到條紋移動，於是有人提出：物體順著以太風的方向會有一個形變，
這個形變的大小剛好抵消以太風造成的光速變化，所以「完全沒有任何的干涉條紋」移動。
這就是 Lorentz–FitzGerald 收縮假說。

在以太系中，儀器以 v 運動。若一條原長 L、與運動方向夾角 θ 的臂，順風分量縮成 √(1 − v²) 倍
（臂向量 a = L(√(1 − v²) cos θ, sin θ)），則往返時間（c = 1）
    t = 2 √(aₓ² + (1 − v²) a_y²) / (1 − v²) = 2L / √(1 − v²)，與角度無關：兩臂一樣長，條紋不動。
動畫：v = 0.6c（誇大，收縮成 0.8 倍才看得出來），左邊不收縮、右邊收縮；虛線是臂原本的長度。

核對：
1. 收縮後各角度的往返時間 = 2L/√(1 − v²)：用在以太系中直接求根算，30 個角度、3 種速度。
2. 不收縮時兩臂時間差 ≠ 0（對照）。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import gamma, MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402


def round_trip(arm, v):
    """以太系中，儀器以 v 沿 +x 運動，臂向量 arm：光去回的總時間（c = 1）。"""
    t1 = brentq(lambda t: np.hypot(arm[0] + v * t, arm[1]) - t, 0, 100)
    t2 = brentq(lambda t: np.hypot(v * t - arm[0], arm[1]) - t, 0, 100)
    return t1 + t2


def arm_vec(th, v, contract):
    f = np.sqrt(1 - v ** 2) if contract else 1.0
    return np.array([f * np.cos(th), np.sin(th)])


for v in (0.1, 0.3, 0.6):
    times = [round_trip(arm_vec(th, v, True), v) for th in np.linspace(0, np.pi, 30)]
    assert np.allclose(times, 2 * gamma(v), atol=1e-10), (v, min(times), max(times))
ok("收縮後：任何角度的往返時間都是 2L/√(1 − v²)（v = 0.1、0.3、0.6，各 30 個角度）")
V = 0.6
d_no = round_trip(arm_vec(0, V, False), V) - round_trip(arm_vec(np.pi / 2, V, False), V)
assert d_no > 0.1
ok(f"對照：不收縮時順風臂比橫向臂多 {d_no:.3f} L/c")

frames = 72
ths = np.linspace(0, np.pi, frames, endpoint=False)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2))
fig.subplots_adjust(top=0.8, bottom=0.03, left=0.02, right=0.98, wspace=0.05)
title(fig, "收縮假說：順風的臂縮短，條紋就不動", "v = 0.6c（誇大）：順風方向縮成 √(1 − v²) = 0.8 倍；虛線是原本的臂長")


def draw(ax, th, contract):
    ax.cla()
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.65, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    for yy in np.linspace(-1.2, 1.2, 5):
        ax.annotate("", xy=(-1.45, yy), xytext=(-1.0, yy), arrowprops=dict(arrowstyle="->", color=COLORS[3], alpha=0.3))
    ts = []
    for k, col in ((0, COLORS[0]), (1, COLORS[1])):
        phi = th + k * np.pi / 2
        a = arm_vec(phi, V, contract)
        a0 = arm_vec(phi, V, False)
        ax.plot([0, a0[0]], [0, a0[1]], color=col, lw=1.5, ls="--", alpha=0.5)
        ax.plot([0, a[0]], [0, a[1]], color=col, lw=4)
        ax.plot(*a, "s", ms=10, color=col)
        ts.append(round_trip(a, V))
    ax.plot(0, 0, "D", ms=9, color=ACCENT)
    diff = ts[0] - ts[1]
    if abs(diff) < 1e-9:
        diff = 0.0                                 # 避免顯示成 -0.000
    col = COLORS[1] if abs(diff) < 1e-6 else COLORS[2]
    ax.text(0, -1.35, f"臂 1：{ts[0]:.3f}　臂 2：{ts[1]:.3f}", ha="center", fontsize=10)
    ax.text(0, -1.6, f"時間差 {diff:+.3f} L/c → " + ("條紋不動" if abs(diff) < 1e-6 else "條紋移動"),
            ha="center", fontsize=11, color=col, fontweight="bold")
    ax.set_title("順風方向收縮" if contract else "不收縮（原本的以太說）", fontsize=12,
                 color=COLORS[1] if contract else COLORS[2])


def update(k):
    draw(axes[0], ths[k], False)
    draw(axes[1], ths[k], True)


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
