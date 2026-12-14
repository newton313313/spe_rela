"""r21 橫向不縮短：玻璃上的兩條粉筆線。

對應逐字稿第 12 節〈長度收縮、橫向尺度與空間對稱性〉[00:39:13]–[00:40:36]：
「月台上的人和火車上的人都伸長手到玻璃上去畫粉筆……如果有一個誰比較高，你是不是就可以確保說它誰在動？」

設想橫向（垂直於運動方向）的尺度在對方看來乘上 k。兩人把手舉到同樣的高度 h，
擦身而過時都在同一塊玻璃上畫線；兩條線誰高誰低是同一塊玻璃上的事實，所有人都同意。
月台的人說火車的手在 kh，火車的人（相對性原理：他的看法和月台對稱）說月台的手在 kh。
k < 1 時月台說火車線較低、火車說月台線較低，互相矛盾；k > 1 也一樣。只有 k = 1 兩條線重合。
另一個看法：先換到火車系再換回來是恆等，所以 k(v)k(−v) = 1；方向對稱 k(v) = k(−v)，得 k² = 1。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sr import MATHPOT_TOOLS  # noqa: E402

sys.path.insert(0, MATHPOT_TOOLS)
from demo_common import ACCENT, COLORS, GREY, ok, plt, save_gif, title  # noqa: E402

H = 1.0
ks = np.linspace(0.6, 1.4, 81)


def verdicts(k):
    """回傳（月台判斷、火車判斷）「火車線減月台線」高度差的正負號：+1 火車線高、−1 較低、0 一樣高。"""
    plat = np.sign(np.round(k * H - H, 9))          # 月台系：火車的手在 kH，自己在 H
    train = np.sign(np.round(H - k * H, 9))         # 火車系：自己在 H，月台的手在 kH
    return int(plat), int(train)


contradict = [k for k in ks if verdicts(k)[0] != verdicts(k)[1]]
fine = [k for k in ks if verdicts(k)[0] == verdicts(k)[1]]
assert len(fine) == 1 and np.isclose(fine[0], 1.0) and len(contradict) == len(ks) - 1
ok(f"掃描 {len(ks)} 個 k：除了 k = 1，月台與火車對「哪條線高」的判斷都互相矛盾")
roots = np.roots([1, 0, -1])                       # k(v)k(−v) = 1 且 k(v) = k(−v) ⇒ k² = 1
assert np.allclose(sorted(roots), [-1, 1])
ok("來回轉換等於恆等加上方向對稱，得 k² = 1；k 必須是正的縮放，所以 k = 1")

# ---- 動畫 ---------------------------------------------------------------------------------
F = 64
kseq = np.r_[np.linspace(0.75, 1.25, 26), np.linspace(1.25, 1.0, 20), np.ones(18)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
title(fig, "橫向尺度不會改變：兩條粉筆線", "假設橫向縮放 k：同一塊玻璃上兩條線誰高誰低，月台與火車的說法必須一致")
fig.subplots_adjust(top=0.80, bottom=0.14, wspace=0.3)
msg_text = fig.text(0.5, 0.04, "", ha="center", fontsize=12)


def panel(ax, name, own, other, who_own, who_other):
    ax.add_patch(plt.Rectangle((0, 0), 4, 1.6, color="#DDEEFF", zorder=0))
    ax.plot([0.3, 1.9], [own, own], color=COLORS[0], lw=4)
    ax.plot([2.1, 3.7], [other, other], color=COLORS[2], lw=4)
    ax.text(1.1, own + 0.06, who_own, ha="center", color=COLORS[0])
    ax.text(2.9, other + 0.06, who_other, ha="center", color=COLORS[2])
    ax.set(xlim=(0, 4), ylim=(0.4, 1.6), xticks=[], yticks=[])
    ax.set_title(name)
    ax.grid(False)


def update(i):
    k = kseq[i]
    a1, a2 = axes
    a1.cla(); a2.cla()
    panel(a1, "月台的人看", H, k * H, "月台的線", "火車的線")
    panel(a2, "火車的人看", k * H, H, "月台的線", "火車的線")
    p, q = verdicts(k)
    if p == q:
        msg, col = "k = 1：兩條線一樣高，兩邊說法一致", COLORS[1]
    else:
        msg = f"k = {k:.2f}：月台說火車線較{'高' if p > 0 else '低'}，火車說火車線較{'高' if q > 0 else '低'} → 矛盾"
        col = COLORS[2]
    msg_text.set_text(msg)
    msg_text.set_color(col)


save_gif(fig, update, F, script_file=__file__, fps=10)
