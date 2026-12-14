"""r01 以太若會波動，世界就會像哈哈鏡。

對應逐字稿 01 狹義相對論的背景與以太假說 [00:00:47]–[00:01:29]：
講者說，如果以太不夠緻密、密度會一直波動，光速就會跟著變來變去，
「你沒事就會看到每個人都會變哈哈鏡」，這和日常經驗不符，所以當時的人認為以太非常緻密。

演示：把以太的波動寫成折射率 n(x, y, t) = 1 + ε·S(x, y, t)，局部光速是 c/n。
光穿過一層厚度 d 的「以太層」後，方向偏折 d·∇n，在距離 D 外看到的格子就被位移 D·d·∇n。
左邊是緻密以太（ε = 10⁻⁴），右邊是不緻密以太（ε = 3%），同一張格子與笑臉，看右邊有沒有變成哈哈鏡。

核對：
1. 光沿一條路徑一步步以 c/n 前進的飛行時間 = ∫ n ds / c（兩種算法）。
2. 位移用的 ∇n 解析式 = 數值差分。
（「折射率波動」只是把講者的定性說法畫出來的模型，屬示意。）
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402

# 以太波動：幾個緩慢移動的平面波疊加（無因次單位）
K = np.array([[1.3, 0.4], [-0.7, 1.1], [0.5, -1.6], [2.1, 0.9]])
PH = np.array([0.0, 1.7, 3.1, 4.4])
OM = np.array([0.6, -0.9, 0.7, 1.1])


def S(x, y, t):
    return sum(np.sin(K[i, 0] * x + K[i, 1] * y + OM[i] * t + PH[i]) for i in range(len(K))) / len(K)


def grad_S(x, y, t):
    gx = sum(K[i, 0] * np.cos(K[i, 0] * x + K[i, 1] * y + OM[i] * t + PH[i]) for i in range(len(K))) / len(K)
    gy = sum(K[i, 1] * np.cos(K[i, 0] * x + K[i, 1] * y + OM[i] * t + PH[i]) for i in range(len(K))) / len(K)
    return gx, gy


def n_field(x, y, t, eps):
    return 1.0 + eps * S(x, y, t)


# ---- 核對 1：局部速度 c/n 的飛行時間 = ∫ n ds / c ----
c = 1.0
eps_test, t_frozen = 0.03, 0.4
y0 = 0.7
L = 6.0
x, tof, ds = 0.0, 0.0, 1e-4
while x < L:                                  # 每一小步以局部光速 c/n 前進
    step = min(ds, L - x)
    n_mid = n_field(x + step / 2, y0, t_frozen, eps_test)
    tof += step / (c / n_mid)
    x += step
tof_int = quad(lambda s: n_field(s, y0, t_frozen, eps_test) / c, 0, L)[0]
assert abs(tof - tof_int) < 1e-9, (tof, tof_int)
ok(f"局部光速 c/n：逐步飛行時間 {tof:.6f} = ∫n ds/c {tof_int:.6f}（真空需 {L / c:.1f}）")

# ---- 核對 2：∇n 解析式 = 數值差分 ----
rng = np.random.default_rng(1)
for _ in range(20):
    px, py, pt = rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(0, 10)
    h = 1e-6
    num = ((S(px + h, py, pt) - S(px - h, py, pt)) / (2 * h), (S(px, py + h, pt) - S(px, py - h, pt)) / (2 * h))
    assert np.allclose(grad_S(px, py, pt), num, atol=1e-7)
ok("位移用的 ∇n 解析式與數值差分一致（20 個隨機點）")

# ---- 畫圖：格子與笑臉經過以太層後的影像 ----
DISPLACE = 14.0                               # D·d，把偏折換成畫面上的位移
lines = []
for g in np.linspace(-3, 3, 13):
    s = np.linspace(-3, 3, 200)
    lines.append((s, np.full_like(s, g)))
    lines.append((np.full_like(s, g), s))
th = np.linspace(0, 2 * np.pi, 200)
face = [(1.8 * np.cos(th), 1.8 * np.sin(th)),
        (-0.65 + 0.22 * np.cos(th), 0.6 + 0.22 * np.sin(th)),
        (0.65 + 0.22 * np.cos(th), 0.6 + 0.22 * np.sin(th)),
        (1.0 * np.cos(np.linspace(np.pi * 1.15, np.pi * 1.85, 80)),
         -0.15 + 1.0 * np.sin(np.linspace(np.pi * 1.15, np.pi * 1.85, 80)))]


def image(xs, ys, t, eps):
    gx, gy = grad_S(xs, ys, t)
    return xs + DISPLACE * eps * gx, ys + DISPLACE * eps * gy


eps_cases = [(1e-4, "緻密以太：密度波動 0.01%"), (0.03, "不緻密以太：密度波動 3%")]
max_shift = DISPLACE * 0.03 * np.abs(K).max()
assert max_shift < 3.0                        # 位移不會把圖案推出畫面
ok(f"最大位移 {max_shift:.2f}，在畫面範圍內")

fig, axes = plt.subplots(1, 2, figsize=(9, 5))
fig.subplots_adjust(top=0.82, bottom=0.08, left=0.03, right=0.97, wspace=0.08)
title(fig, "以太若會波動，世界就像哈哈鏡", "光速 = c/n，以太密度一波動，穿過它看到的影像就跟著扭曲")
fig.text(0.5, 0.025, "背景深淺 = 折射率 n（以太密度）；格子與笑臉是放在以太層後面的圖案", ha="center", fontsize=9, color=GREY)
xs_bg, ys_bg = np.meshgrid(np.linspace(-3.6, 3.6, 120), np.linspace(-3.6, 3.6, 120))


def update(k):
    t = k * 0.12
    for ax, (eps, name) in zip(axes, eps_cases):
        ax.cla()
        ax.imshow(n_field(xs_bg, ys_bg, t, 0.03 if eps > 1e-3 else 1e-4), extent=(-3.6, 3.6, -3.6, 3.6),
                  origin="lower", cmap="PuBu", vmin=0.97, vmax=1.03, alpha=0.55)
        for lx, ly in lines:
            ax.plot(*image(lx, ly, t, eps), color=COLORS[0], lw=0.8)
        for fx, fy in face:
            ax.plot(*image(fx, fy, t, eps), color=ACCENT, lw=2.4)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-3.6, 3.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(name, fontsize=11, color=COLORS[1] if eps < 1e-3 else COLORS[2])


save_gif(fig, update, frames=60, script_file=__file__, fps=10)
