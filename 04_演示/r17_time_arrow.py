"""r17 時間之箭：倒帶的少數粒子 vs. 擴散的大量粒子。

對應逐字稿第 10 節〈萊布尼茨的時間觀與時間之箭〉[00:32:37]：
「假裝現在全宇宙的分子都倒過來走，那時間是不是倒退？」

左圖：6 顆彼此以軟球斥力碰撞的粒子，用時間可逆的 velocity Verlet 積分。
先往前走，再把所有速度反向繼續走同樣步數，粒子回到起點：微觀的力學方程不分過去未來。
右圖：2000 顆粒子一開始擠在盒子左邊四分之一，自由飛行並在牆壁反彈。
把盒子切成 8×8 格算粗粒化熵 S = −Σ p ln p，它幾乎單調上升到最大值 ln 64：
巨觀上看得出時間的方向。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

rng = np.random.default_rng(1)

# ---- 左：少數粒子，軟球斥力，可逆積分 ---------------------------------------------------
L, R0, K = 4.0, 0.5, 40.0            # 盒子邊長、作用半徑、斥力強度


def forces(p):
    f = np.zeros_like(p)
    for i in range(len(p)):
        d = p[i] - p
        r = np.linalg.norm(d, axis=1)
        m = (r > 0) & (r < R0)
        f[i] = (K * (R0 - r[m])[:, None] * d[m] / r[m][:, None]).sum(0)
    return f


def wall(p, v):
    """鏡面反彈（可逆）：超出牆就鏡射位置並反轉速度。"""
    for k in range(2):
        lo, hi = p[:, k] < 0, p[:, k] > L
        p[lo, k] *= -1
        p[hi, k] = 2 * L - p[hi, k]
        v[lo | hi, k] *= -1


def verlet(p, v, n, dt=0.004):
    traj = [p.copy()]
    a = forces(p)
    for _ in range(n):
        v = v + 0.5 * dt * a
        p = p + dt * v
        wall(p, v)
        a = forces(p)
        v = v + 0.5 * dt * a
        traj.append(p.copy())
    return p, v, traj


p0 = rng.uniform(0.6, L - 0.6, (6, 2))
v0 = rng.normal(0, 1.2, (6, 2))
N_STEP = 600
p1, v1, fwd = verlet(p0.copy(), v0.copy(), N_STEP)
p2, v2, back = verlet(p1.copy(), -v1, N_STEP)
err = np.abs(p2 - p0).max()
assert err < 1e-6, err
ok(f"6 顆粒子走 {N_STEP} 步後速度反向，再走 {N_STEP} 步回到起點，最大誤差 {err:.1e}")
assert np.allclose(-v2, v0, atol=1e-6)
ok("倒帶後的速度也正好是初速的反向")

# ---- 右：大量粒子擴散與粗粒化熵 ---------------------------------------------------------
NP, NB = 2000, 8
gp = np.column_stack([rng.uniform(0, L / 4, NP), rng.uniform(0, L, NP)])
gv = rng.normal(0, 1.0, (NP, 2))


def entropy(p):
    h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=NB, range=[[0, L], [0, L]])
    q = h.ravel() / h.sum()
    q = q[q > 0]
    return -(q * np.log(q)).sum()


g_traj, S = [gp.copy()], [entropy(gp)]
for _ in range(60):
    for _ in range(5):
        gp = gp + 0.02 * gv
        wall(gp, gv)
    g_traj.append(gp.copy())
    S.append(entropy(gp))
S = np.array(S)
Smax = np.log(NB * NB)
assert S[0] < 0.75 * Smax and S[-1] > 0.97 * Smax
assert np.all(np.diff(S) > -0.02), np.diff(S).min()
ok(f"粗粒化熵從 {S[0]:.2f} 升到 {S[-1]:.2f}（最大 ln64 = {Smax:.2f}），每步下降不超過 0.02（統計漲落）")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
title(fig, "時間之箭：力學可以倒帶，熵不會", "左：少數粒子倒帶回到原狀｜中、右：大量粒子擴散，粗粒化熵只增不減")
fig.subplots_adjust(top=0.80, bottom=0.12, wspace=0.3)
F = 60
show = [fwd[int(i * N_STEP / 29)] for i in range(30)] + [back[int(i * N_STEP / 29)] for i in range(30)]


def update(k):
    for ax in (ax1, ax2, ax3):
        ax.cla()
    p = show[k]
    ax1.scatter(*p0.T, s=160, facecolors="none", edgecolors=GREY, linestyle="--")
    ax1.scatter(*p.T, s=160, c=COLORS[:6])
    ax1.set(xlim=(0, L), ylim=(0, L), aspect="equal", xticks=[], yticks=[])
    ax1.set_title("往前走" if k < 30 else "速度反向：倒帶", color=COLORS[0] if k < 30 else COLORS[2])
    if k == F - 1:
        ax1.text(L / 2, -0.35, f"回到虛線起點（誤差 {err:.0e}）", ha="center", va="top", fontsize=9)
    gk = g_traj[k]
    ax2.scatter(*gk.T, s=2, color=COLORS[3], alpha=0.6)
    ax2.set(xlim=(0, L), ylim=(0, L), aspect="equal", xticks=[], yticks=[])
    for t in np.linspace(0, L, NB + 1)[1:-1]:
        ax2.axvline(t, color=GREY, lw=0.4)
        ax2.axhline(t, color=GREY, lw=0.4)
    ax2.set_title("2000 顆粒子擴散（8×8 格）")
    ax3.plot(S[:k + 1], color=ACCENT, lw=2.5)
    ax3.axhline(Smax, color=GREY, ls="--")
    ax3.text(1, Smax - 0.12, "最大值 ln 64", color=GREY, fontsize=9, va="top")
    ax3.set(xlim=(0, F), ylim=(S[0] - 0.2, Smax + 0.2), xlabel="時間（格）", ylabel="粗粒化熵 S")
    ax3.set_title("熵只會增加")


save_gif(fig, update, F, script_file=__file__, fps=10)
