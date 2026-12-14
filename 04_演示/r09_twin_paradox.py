"""r09 雙生子悖論的時空圖。

對應第三版逐字稿 05〈雙生子悖論與慣性參考系〉[00:14:10]–[00:14:35]：雙胞胎一個留在地球，
一個搭火箭出去、折返、回來，回來時誰比較年輕？講者說實驗的結果是出去再回來的人比較年輕。

演示：在時空圖（橫軸 x、縱軸 t，c = 1）上，地球上的人走直線，旅行者以 v = 0.6 走出去、
在 t = T 轉彎、再以 −0.6 回來，走成折線。兩人各自的固有時間沿世界線累積：
τ = ∫√(1 − v²) dt。地球上的人 τ = 2T，旅行者 τ = 2T/γ。
旅行者的速度在轉彎處不連續，所以積分分兩段做。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sr import MATHPOT_TOOLS, gamma  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

V, T = 0.6, 5.0                     # 速度（c 為單位）、轉彎時刻（年）
G = gamma(V)


def x_traveler(t):
    t = np.asarray(t, float)
    return np.where(t <= T, V * t, V * T - V * (t - T))


def v_traveler(t):
    return np.where(np.asarray(t, float) <= T, V, -V)


def tau_traveler_numeric(t_end, n=20001):
    """分兩段做梯形積分，避開轉彎處的速度不連續。"""
    total = 0.0
    for a, b in ((0.0, min(t_end, T)), (T, t_end)):
        if b <= a:
            continue
        s = np.linspace(a, b, n)
        vel = np.full_like(s, V if a < T else -V)
        total += np.trapz(np.sqrt(1 - vel ** 2), s)
    return total


# ---- 核對 ---------------------------------------------------------------------------------
tau_num = tau_traveler_numeric(2 * T)
assert np.isclose(tau_num, 2 * T / G, rtol=1e-12)
ok(f"旅行者固有時間：數值積分 {tau_num:.6f} 年 = 解析式 2T/γ = {2 * T / G:.6f} 年")
assert np.isclose(G, 1.25) and np.isclose(2 * T / G, 8.0)
ok("v = 0.6 時 γ = 1.25：地球上過 10 年，旅行者只過 8 年")
assert np.isclose(x_traveler(2 * T), 0.0)
ok("旅行者在 t = 2T 回到地球（x = 0），兩人重逢在同一個時空點")
# 在轉彎前一刻，兩種算法（逐點與累積）也一致
for t_chk in (2.0, 5.0, 7.5):
    assert np.isclose(tau_traveler_numeric(t_chk), t_chk / G, rtol=1e-10)
ok("任何時刻 t，旅行者的固有時間都是 t/γ（兩段積分拼接正確）")

# ---- 動畫 ---------------------------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 5.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
title(fig, "雙生子悖論：誰比較年輕？", "地球上的人走直線，旅行者走折線；固有時間 τ = ∫√(1−v²) dt 沿世界線累積（c = 1）")
FRAMES = 70
ts_all = np.linspace(0, 2 * T, 400)


def update(k):
    t = 2 * T * k / (FRAMES - 1)
    ax.cla()
    bx.cla()
    # 光錐
    for s in (1, -1):
        ax.plot(s * np.linspace(0, 6, 2), np.linspace(0, 6, 2), color=GREY, ls=":", lw=1)
    ax.plot(np.zeros_like(ts_all), ts_all, color=COLORS[0], lw=1, alpha=0.25)
    ax.plot(x_traveler(ts_all), ts_all, color=COLORS[2], lw=1, alpha=0.25)
    seg = ts_all[ts_all <= t]
    ax.plot(np.zeros_like(seg), seg, color=COLORS[0], lw=3, label="留在地球")
    ax.plot(x_traveler(seg), seg, color=COLORS[2], lw=3, label="旅行者（v = ±0.6）")
    ax.plot([0], [t], "o", color=COLORS[0], ms=9)
    ax.plot([x_traveler(t)], [t], "o", color=COLORS[2], ms=9)
    ax.annotate("轉彎（速度不連續）", (V * T, T), (V * T - 2.6, T + 1.2), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("位置 x（光年）")
    ax.set_ylabel("地球的時間 t（年）")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"時空圖  t = {t:4.1f} 年", fontsize=11)
    # 右邊：兩人的固有時間（年紀）
    tau_e, tau_t = t, tau_traveler_numeric(t, n=2001)
    bars = bx.bar(["留在地球", "旅行者"], [tau_e, tau_t], color=[COLORS[0], COLORS[2]], width=0.55)
    for b, val in zip(bars, (tau_e, tau_t)):
        bx.text(b.get_x() + b.get_width() / 2, val + 0.2, f"{val:.2f} 年", ha="center", fontsize=11)
    bx.set_ylim(0, 12)
    bx.set_ylabel("自己手錶走過的時間 τ（年）")
    bx.set_title("固有時間（年紀增加量）", fontsize=11)
    if k == FRAMES - 1:
        bx.text(0.5, 11.0, f"重逢：旅行者少老 {tau_e - tau_t:.1f} 年", ha="center", fontsize=12,
                color=ACCENT, fontweight="bold", transform=bx.transData)
    fig.subplots_adjust(top=0.84, wspace=0.28)


save_gif(fig, update, frames=FRAMES, script_file=__file__, fps=10)
