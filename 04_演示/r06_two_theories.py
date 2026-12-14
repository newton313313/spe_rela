"""r06 兩種理論、同一個預測：奧卡姆剃刀選比較少假設的那個。

對應逐字稿 03 光速不變、以太與奧卡姆剃刀 [00:08:09]–[00:11:42]：
「所有物體順著以太會收縮」和「光速不變」這兩個說法，對 Michelson–Morley 實驗給出同樣的結果，
在其他論證之前沒辦法說哪一個比較高明。愛因斯坦不是用實驗否決以太，而是理論上不需要它：
如無必要，勿增實體（像空氣中一條看不到、摸不到、不會噴火的龍）。

演示：把 v 從 0 慢慢加到 0.6c，畫出三種說法預測的兩臂時間差（隨儀器轉角 θ）：
  ‧ 以太、不收縮：時間差 ∝ cos 2θ，隨 v 長大。
  ‧ 以太 ＋ 順風收縮：在以太系中直接求根算出，處處為 0。
  ‧ 沒有以太、光速對任何慣性觀測者都是 c：在儀器系中兩臂都是 2L/c，處處為 0。
後兩條曲線完全重合；右邊列出兩種理論各需要的假設。

補充（不在逐字稿）：要讓以太說在所有實驗都和相對論一樣，除了長度收縮還得加上時鐘變慢
（Kennedy–Thorndike 實驗用兩臂不等長檢驗這點）；本演示只比較 Michelson–Morley 實驗。

核對：
1. 「以太＋收縮」的時間差逐點等於「光速不變」的 0（v 的 13 個值 × 37 個角度，誤差 < 10⁻¹⁰）。
2. 不收縮的時間差與解析式 2L[√(1 − v² sin²θ) − √(1 − v² cos²θ)]/(1 − v²) 一致。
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


def round_trip(arm, v):
    if v == 0:
        return 2 * np.hypot(*arm)
    t1 = brentq(lambda t: np.hypot(arm[0] + v * t, arm[1]) - t, 0, 100)
    t2 = brentq(lambda t: np.hypot(v * t - arm[0], arm[1]) - t, 0, 100)
    return t1 + t2


def dt_ether(th, v, contract):
    f = np.sqrt(1 - v ** 2) if contract else 1.0
    a1 = (f * np.cos(th), np.sin(th))
    a2 = (f * np.cos(th + np.pi / 2), np.sin(th + np.pi / 2))
    return round_trip(a1, v) - round_trip(a2, v)


def dt_relativity(th, v):
    return 2.0 - 2.0                         # 儀器系中光速 = c，兩臂都是 2L/c


ths = np.linspace(0, np.pi, 37)
for v in np.linspace(0, 0.6, 13):
    a = np.array([dt_ether(t, v, True) for t in ths])
    b = np.array([dt_relativity(t, v) for t in ths])
    assert np.max(np.abs(a - b)) < 1e-10, v
    c0 = np.array([dt_ether(t, v, False) for t in ths])
    ana = 2 * (np.sqrt(1 - v ** 2 * np.sin(ths) ** 2) - np.sqrt(1 - v ** 2 * np.cos(ths) ** 2)) / (1 - v ** 2)
    assert np.allclose(c0, ana, atol=1e-10)
ok("以太＋收縮 與 光速不變：13 個速度 × 37 個角度的預測完全相同")
ok("不收縮的以太說：數值與解析式一致")

frames = 60
vs = np.concatenate([np.linspace(0, 0.6, 45), np.full(15, 0.6)])
fig = plt.figure(figsize=(9.5, 5.2))
title(fig, "兩種理論，同一個預測", "以太＋收縮 與 光速不變 對 Michelson–Morley 實驗給的時間差完全一樣")
ax = fig.add_axes([0.08, 0.12, 0.52, 0.66])
axr = fig.add_axes([0.63, 0.1, 0.35, 0.7])
tt = np.linspace(0, np.pi, 90)


def update(k):
    v = vs[k]
    ax.cla()
    ax.plot(np.degrees(tt), [dt_ether(t, v, False) for t in tt], color=COLORS[2], lw=2.5, label="以太、不收縮")
    ax.plot(np.degrees(tt), [dt_ether(t, v, True) for t in tt], color=COLORS[0], lw=6, alpha=0.45, label="以太 ＋ 順風收縮")
    ax.plot(np.degrees(tt), [dt_relativity(t, v) for t in tt], color=COLORS[1], lw=2, ls="--", label="沒有以太、光速不變")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.9, 0.9)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel("儀器轉角 θ（度）", fontsize=10)
    ax.set_ylabel("兩臂時間差（L/c）", fontsize=10)
    ax.set_title(f"v = {v:.2f} c", fontsize=12)
    ax.legend(fontsize=9, loc="lower left")
    axr.cla()
    axr.axis("off")
    axr.set_xlim(0, 1)
    axr.set_ylim(0, 1)
    axr.text(0.02, 0.95, "需要的假設", fontsize=12, fontweight="bold")
    axr.text(0.02, 0.83, "以太 ＋ 收縮", fontsize=11, color=COLORS[0], fontweight="bold")
    axr.text(0.06, 0.74, "① 有以太（看不到、摸不到）", fontsize=9.5)
    axr.text(0.06, 0.66, "② 光在以太中速度是 c", fontsize=9.5)
    axr.text(0.06, 0.58, "③ 物體順著以太風收縮", fontsize=9.5)
    axr.text(0.02, 0.44, "光速不變", fontsize=11, color=COLORS[1], fontweight="bold")
    axr.text(0.06, 0.35, "① 光速對所有慣性觀測者都是 c", fontsize=9.5)
    axr.text(0.02, 0.18, "預測一樣 → 如無必要，勿增實體", fontsize=10.5, color=ACCENT, fontweight="bold")
    axr.text(0.02, 0.09, "（以太就像空氣中看不到的龍）", fontsize=9, color=GREY)


save_gif(fig, update, frames=frames, script_file=__file__, fps=10)
