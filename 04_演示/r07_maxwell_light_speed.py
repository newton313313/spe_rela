"""r07 Maxwell 方程：真空裡的電磁波速度是 1/√(μ₀ε₀) = c，不需要以太。

對應逐字稿 04 Maxwell 方程與相對性原理 [00:11:54]–[00:12:24]：
講者說 Maxwell 方程最簡單的結果就是光速不變：在真空中用 Maxwell 方程描述光，不需要以太，
可以推導出光速是一個定值；在介質中不一定，因為介質裡有感生的電場和磁場會影響光。

演示：
  ‧ 左邊：互相垂直的電場 E（紅）與磁場 B（藍）一起沿 z 方向前進的平面電磁波。
  ‧ 右邊：用 Yee 有限差分法直接解一維 Maxwell 方程 ∂E/∂t = −(1/ε)∂B/∂z、∂B/∂t = −(1/μ)∂E/∂z，
    同一個脈衝在真空（ε = μ = 1）與介質（ε = 4）中跑，量它的速度。

核對：
1. 1/√(μ₀ε₀) 用 CODATA 數值算出 2.998×10⁸ m/s，等於定義的光速 c。
2. 有限差分量到的脈衝速度 = 1/√(με)：真空 1、介質 0.5（誤差 < 1%）。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
import numpy as np  # noqa: E402
from scipy import constants  # noqa: E402
from demo_common import plt, save_gif, title, ok, COLORS, ACCENT, GREY  # noqa: E402

# ---- 核對 1：SI 常數 ----
c_maxwell = 1 / np.sqrt(constants.mu_0 * constants.epsilon_0)
assert abs(c_maxwell - constants.c) / constants.c < 1e-9
ok(f"1/√(μ₀ε₀) = {c_maxwell:.6e} m/s = c")

# ---- 一維 Yee 有限差分 ----
NZ, DZ, DT = 1200, 1.0, 0.5


def run(eps, mu, steps):
    E = np.zeros(NZ)
    B = np.zeros(NZ - 1)
    z = np.arange(NZ) * DZ
    E[:] = np.exp(-((z - 150) / 12) ** 2)                 # 初始脈衝
    B[:] = np.exp(-((z[:-1] + DZ / 2 - 150 + DT / (2 * np.sqrt(mu * eps))) / 12) ** 2) * np.sqrt(eps / mu)  # 讓脈衝往 +z 走
    hist = []
    for n in range(steps):
        B -= DT / mu * (E[1:] - E[:-1]) / DZ
        E[1:-1] -= DT / eps * (B[1:] - B[:-1]) / DZ
        hist.append(E.copy())
    return z, hist


def peak_speed(z, hist, n1, n2):
    p1 = z[np.argmax(hist[n1])]
    p2 = z[np.argmax(hist[n2])]
    return (p2 - p1) / ((n2 - n1) * DT)


STEPS = 1400
z, h_vac = run(1.0, 1.0, STEPS)
_, h_med = run(4.0, 1.0, STEPS)
v_vac, v_med = peak_speed(z, h_vac, 200, 1200), peak_speed(z, h_med, 200, 1200)
assert abs(v_vac - 1.0) < 0.01 and abs(v_med - 0.5) < 0.01, (v_vac, v_med)
ok(f"有限差分量到的速度：真空 {v_vac:.3f}（理論 1）、介質 ε = 4 時 {v_med:.3f}（理論 0.5）")

frames = 60
fig = plt.figure(figsize=(9.5, 5.2))
title(fig, "Maxwell 方程給出光速：c = 1/√(μ₀ε₀)", f"真空中 1/√(μ₀ε₀) = {c_maxwell:.4e} m/s，只由兩個常數決定，與誰在看無關")
ax3 = fig.add_axes([0.0, 0.03, 0.47, 0.8], projection="3d")
axs = fig.add_axes([0.55, 0.13, 0.42, 0.66])
zz = np.linspace(0, 4 * np.pi, 160)


def update(k):
    ph = 2 * np.pi * k / frames
    ax3.cla()
    Ez = np.sin(zz - ph)
    ax3.plot(zz, np.zeros_like(zz), Ez, color=COLORS[2], lw=2)
    ax3.plot(zz, Ez, np.zeros_like(zz), color=COLORS[0], lw=2)
    for i in range(0, len(zz), 8):
        ax3.plot([zz[i], zz[i]], [0, 0], [0, Ez[i]], color=COLORS[2], lw=0.8, alpha=0.6)
        ax3.plot([zz[i], zz[i]], [0, Ez[i]], [0, 0], color=COLORS[0], lw=0.8, alpha=0.6)
    ax3.plot([0, 4 * np.pi], [0, 0], [0, 0], color=GREY, lw=1)
    ax3.text(4 * np.pi, 0, 1.25, "E", color=COLORS[2], fontsize=13)
    ax3.text(4 * np.pi, 1.25, 0, "B", color=COLORS[0], fontsize=13)
    ax3.text(2 * np.pi, 0, -1.7, "傳播方向 z →", fontsize=10, ha="center")
    ax3.set_xlim(0, 4 * np.pi)
    ax3.set_ylim(-1.3, 1.3)
    ax3.set_zlim(-1.3, 1.3)
    ax3.view_init(elev=18, azim=-60)
    ax3.set_axis_off()
    n = int(k / (frames - 1) * (STEPS - 1))
    axs.cla()
    axs.plot(z, h_vac[n] + 1.4, color=ACCENT, lw=2, label=f"真空：速度 {v_vac:.2f}")
    axs.plot(z, h_med[n], color=COLORS[3], lw=2, label=f"介質 ε = 4：速度 {v_med:.2f}")
    axs.set_xlim(0, NZ)
    axs.set_ylim(-0.4, 2.7)
    axs.set_yticks([])
    axs.set_xlabel("位置 z（格點）", fontsize=9)
    axs.set_title(f"直接解 Maxwell 方程（時間 {n * DT:.0f}）", fontsize=11)
    axs.legend(fontsize=9, loc="upper right")


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
