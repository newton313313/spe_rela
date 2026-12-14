"""演示動畫共用的繪圖設定：中文字型、配色、輸出 GIF、對數刻度。

用法（在任何計畫的演示程式開頭）：

    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from demo_common import plt, save_gif, title, ok, log_ticks, COLORS, ACCENT

    fig, ax = plt.subplots(figsize=(8, 4.5))
    def update(k): ...
    assert ...                      # 畫圖前先核對圖上的數字
    save_gif(fig, update, frames=60, script_file=__file__)   # 輸出到與程式同名的 .gif

整理自 threshold_demos、solidstate4、arxiv_2311.13915 等計畫裡各自的 demo_common.py；
差別只在 GIF 改存到「呼叫它的程式」旁邊，而不是本檔旁邊。
"""
from __future__ import annotations

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation, font_manager  # noqa: E402

# 中文字型：只用這台電腦真的有的（不然 matplotlib 每畫一個字就警告一次）；缺字時逐字退回 DejaVu Sans
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
CJK_FONTS = [f for f in ("Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "Noto Sans TC") if f in _INSTALLED]
plt.rcParams["font.sans-serif"] = CJK_FONTS + ["DejaVu Sans"]
plt.rcParams["font.family"] = CJK_FONTS + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["figure.dpi"] = 80
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
ACCENT = "#DD8452"
GREY = "#7F7F7F"


def out_path(script_file: str, ext: str = ".gif") -> str:
    """與 script_file 同資料夾、同主檔名、副檔名 ext 的路徑。"""
    base = os.path.splitext(os.path.abspath(script_file))[0]
    return base + ext


def save_gif(fig, update, frames, script_file: str, fps: int = 8, init=None) -> str:
    """用 PillowWriter（不需要 ffmpeg）把動畫存成與 script_file 同名的 GIF，回傳路徑。"""
    path = out_path(script_file)
    anim = animation.FuncAnimation(fig, update, frames=frames, init_func=init, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    n = frames if isinstance(frames, int) else len(list(frames))
    print(f"已輸出 {os.path.basename(path)}（{n} 格）")
    return path


def title(fig, text: str, sub: str | None = None):
    """圖的大標題，sub 是灰色的副標題。"""
    fig.suptitle(text, fontsize=14, fontweight="bold", y=0.985)
    if sub:
        fig.text(0.5, 0.915, sub, ha="center", fontsize=10, color="#444444")


def ok(msg: str):
    """印出一行「✔ 核對通過」的訊息。"""
    print("  ✔ " + msg)


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def log_ticks(*axes):
    """對數座標的刻度改用 Unicode 上標（10⁻⁴），避開 mathtext 在中文字型裡缺負號的問題。

    傳入 ax.xaxis 或 ax.yaxis。
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: "10" + str(int(round(math.log10(v)))).translate(_SUP) if v > 0 else "")
    for axis in axes:
        axis.set_major_locator(LogLocator(base=10))
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())
