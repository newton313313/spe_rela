"""手寫風格的板書／示意圖：火柴人、火車箱、箭頭、碼錶、尺、大括號、帶下標的字，以及「白板逐步長出來」的時間軸。

從本專案 05_板書/board.py（重畫狹義相對論課的電子白板）抽出來。要畫示意圖時，直接在座標上呼叫這些函式，
不必每次重新設計火柴人怎麼畫。

座標慣例：y 軸向下（和截圖像素一樣），所以可以直接量截圖上的位置來放東西。單位隨你，建議用截圖像素。

基本用法：

    import sys; sys.path.insert(0, r"<sketch.py 所在的資料夾>")
    from sketch import Board, plt

    b = Board(0, 900, 0, 500)                 # 白板範圍 x0, x1, y0, y1（y 向下）
    fig, ax = b.figure(width_in=12)           # 依範圍算好長寬比
    b.text(ax, 40, 60, "Special relativity.", 21)
    b.man(ax, 120, 200, 40, arms="out")       # (x, y) 是腳底，40 是身高
    b.box(ax, 200, 150, 260, 200); b.arrow(ax, 260, 175, 290, 175); b.text(ax, 293, 180, "v", 15)
    b.row(ax, 300, 300, [("(c - v)δt", 16, 0), ("1", 10, 4), ("= L/2", 16, 0)])   # 下標：(字, 字級, 往下位移)
    fig.savefig("out.png")

時間軸（白板逐步出現、可擦掉）：

    tl = Timeline(b)
    @tl.add("ether", "0:50", sec=1)              # 第 0:50 出現，屬於第 1 段
    def _(ax): b.text(ax, 322, 64, "ether", 21)
    @tl.add("arc", "42:23", sec=12, end="43:26") # 43:26 擦掉
    def _(ax): ...
    tl.draw_state(ax, tl.sec("45:00"))            # 畫出某一時刻的整面白板
    tl.save_gif("out.gif", captions={1: "標題"})  # 每個出現／擦掉的時刻一格
    tl.crop_section(1, at="0:50", out="sec_01.png")  # 只裁出某一段（周圍留白）

注意（這台電腦的坑）：
- 手寫字型用 Windows 的 Ink Free（C:\\Windows\\Fonts\\Inkfree.ttf），沒有則退回 Comic Sans。
  Ink Free 沒有 ′ − ₁ ₂ 和向量箭頭 ⃗：text() 會自動把 ′→'、−→-；下標用 row()，向量用 vec()。
- 字級是 point，換了圖的尺寸字的相對大小就會變。做 GIF 時要用和靜態圖一樣的白板尺寸
  （Timeline.save_gif 已處理：白板部分固定用 figure() 的尺寸，字幕另外加在下方）。
- 下標、接續的字要用 row()：它會量出前一段字的實際寬度再接，不會疊字。

自我測試：python sketch.py  → 在本檔旁輸出 sketch_gallery.png（所有圖元一覽）
"""
from __future__ import annotations

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from PIL import Image  # noqa: E402

INK = "#1d3f9a"
_INKFREE = r"C:\Windows\Fonts\Inkfree.ttf"
HAND = font_manager.FontProperties(fname=_INKFREE) if os.path.exists(_INKFREE) else font_manager.FontProperties(family="Comic Sans MS")
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
CJK = [f for f in ("Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC") if f in _INSTALLED]
plt.rcParams["font.family"] = CJK + ["DejaVu Sans"]

# Ink Free 缺的字 → 替代字
_FALLBACK = {"′": "'", "″": "''", "−": "-", "–": "-", "×": "x"}


def sec(mmss: str) -> int:
    """'12:34' 或 '1:02:03' → 秒。"""
    p = [int(x) for x in mmss.split(":")]
    return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]


class Board:
    """一面白板：記住範圍與墨水顏色，提供各種圖元。所有座標 y 向下。"""

    def __init__(self, x0, x1, y0, y1, ink=INK, lw=1.6):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.ink, self.lw = ink, lw

    # ---- 版面 ----
    def figure(self, width_in=15.4, dpi=130):
        h = width_in * (self.y1 - self.y0) / (self.x1 - self.x0)
        fig, ax = plt.subplots(figsize=(width_in, h), dpi=dpi)
        fig.subplots_adjust(0, 0, 1, 1)
        self.setup(ax)
        return fig, ax

    def setup(self, ax):
        ax.cla()
        ax.set_xlim(self.x0, self.x1)
        ax.set_ylim(self.y1, self.y0)
        ax.set_aspect("equal")
        ax.axis("off")

    # ---- 字 ----
    def text(self, ax, x, y, s, size=17, **kw):
        for a, b in _FALLBACK.items():
            s = s.replace(a, b)
        return ax.text(x, y, s, fontproperties=HAND, fontsize=size, color=self.ink, va="baseline", **kw)

    def row(self, ax, x, y, parts, gap=2):
        """接續寫幾段字（量實際寬度再接）。parts = [(字, 字級, 往下位移), ...]，下標用較小字級、位移 +4。回傳結尾 x。"""
        r = ax.figure.canvas.get_renderer()
        sx = ax.bbox.width / (ax.get_xlim()[1] - ax.get_xlim()[0])
        for txt, size, dy in parts:
            t = self.text(ax, x, y + dy, txt, size)
            x += t.get_window_extent(r).width / sx + gap
        return x

    def sub(self, ax, x, y, base, sub, rest="", size=17):
        """像 C_front = c - v：base、下標 sub、接著 rest。"""
        return self.row(ax, x, y, [(base, size, 0), (sub, size * 0.62, 5)] + ([(rest, size, 0)] if rest else []))

    def vec(self, ax, x, y, s, size=15):
        """字上方加向量箭頭（Ink Free 沒有組合箭頭字元）。"""
        t = self.text(ax, x, y, s, size)
        r = ax.figure.canvas.get_renderer()
        bb = t.get_window_extent(r).transformed(ax.transData.inverted())
        self.arrow(ax, bb.x0 + 1, bb.y1 - 2, bb.x1, bb.y1 - 2, lw=1.1)
        return t

    # ---- 線與形狀 ----
    def line(self, ax, pts, lw=None):
        pts = np.asarray(pts, float)
        ax.plot(pts[:, 0], pts[:, 1], color=self.ink, lw=lw or self.lw, solid_capstyle="round")

    def curve(self, ax, xs, ys, lw=None):
        ax.plot(xs, ys, color=self.ink, lw=lw or self.lw)

    def arrow(self, ax, x0, y0, x1, y1, rad=0.0, lw=1.5, both=False):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="<->" if both else "->", mutation_scale=11,
                                     color=self.ink, lw=lw, connectionstyle=f"arc3,rad={rad}"))

    def box(self, ax, x0, y0, x1, y1, r=5):
        """圓角框（車廂、房間）。"""
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fill=False, ec=self.ink, lw=self.lw))

    def skew(self, ax, x0, y0, x1, y1, k=6):
        """平行四邊形（手畫的歪框、尺）。"""
        ax.add_patch(Polygon([(x0 + k, y0), (x1 + k, y0), (x1 - k, y1), (x0 - k, y1)], closed=True,
                             fill=False, ec=self.ink, lw=self.lw))

    def ellipse(self, ax, cx, cy, w, h, angle=0.0, lw=None):
        ax.add_patch(Ellipse((cx, cy), w, h, angle=angle, fill=False, ec=self.ink, lw=lw or self.lw))

    def circle(self, ax, cx, cy, r, lw=1.4):
        ax.add_patch(Circle((cx, cy), r, fill=False, ec=self.ink, lw=lw))

    def blob(self, ax, cx, cy, rx, ry, wobble=6):
        """手畫的蛋形圈（圈起一張「快照」之類）。"""
        t = np.linspace(0, 2 * np.pi, 120)
        self.curve(ax, cx + rx * np.cos(t) + wobble * np.sin(2 * t), cy + ry * np.sin(t) - wobble * np.cos(t) ** 2)

    def brace(self, ax, x, y0, y1, w=6):
        """左大括號，從 y0 到 y1。"""
        t = np.linspace(0, 1, 60)
        xs = x + 0.7 * w * np.cos(np.pi * t * 2) ** 2 - w * np.exp(-((t - 0.5) / 0.05) ** 2)
        self.line(ax, np.c_[xs, y0 + (y1 - y0) * t], 1.5)

    def bracket(self, ax, x0, x1, y, label=None, size=14):
        """尺寸標註 |———|，下面可寫字（例如 L/2）。"""
        self.line(ax, [(x0, y), (x1, y)])
        self.line(ax, [(x0, y - 4), (x0, y + 4)], 1.2)
        self.line(ax, [(x1, y - 4), (x1, y + 4)], 1.2)
        if label:
            self.text(ax, (x0 + x1) / 2 - 0.3 * size * len(label) / 2, y + 1.4 * size, label, size)

    # ---- 圖示 ----
    def man(self, ax, x, y, s=12, arms="down", lean=0.0, halo=False):
        """火柴人：(x, y) 是腳底，s 是身高。arms: down / out（平舉）/ reach（一手往右上伸）。halo 加光環。"""
        hx, hy = x + lean * s, y - s
        self.circle(ax, hx, hy + 0.17 * s, 0.17 * s)
        self.line(ax, [(hx, hy + 0.34 * s), (x, y - 0.38 * s)], 1.4)
        self.line(ax, [(x - 0.28 * s, y), (x, y - 0.38 * s), (x + 0.28 * s, y)], 1.4)
        ay = hy + 0.5 * s
        if arms == "out":
            self.line(ax, [(hx - 0.35 * s, ay), (hx + 0.35 * s, ay)], 1.4)
        elif arms == "reach":
            self.line(ax, [(hx - 0.3 * s, ay + 0.15 * s), (hx, ay), (hx + 0.35 * s, ay - 0.3 * s)], 1.4)
        else:
            self.line(ax, [(hx - 0.3 * s, ay + 0.25 * s), (hx, ay), (hx + 0.3 * s, ay + 0.25 * s)], 1.4)
        if halo:
            self.ellipse(ax, hx, hy - 0.08 * s, 0.4 * s, 0.12 * s)

    def train(self, ax, x0, y0, x1, y1, v="v", man=True, arms="down", skewed=False):
        """車廂（框＋車上的人＋往右的速度箭頭與標籤）。v=None 不畫箭頭。"""
        (self.skew if skewed else self.box)(ax, x0, y0, x1, y1)
        if man:
            self.man(ax, (x0 + x1) / 2, y1 - 3, 0.75 * (y1 - y0), arms=arms)
        if v:
            ym = (y0 + y1) / 2
            self.arrow(ax, x1, ym, x1 + 18, ym)
            self.text(ax, x1 + 21, ym + 4, v, 15)

    def clock(self, ax, x, y, r=10, plus=False):
        """碼錶（上方有按鈕、一根指針）；plus=True 畫成圓裡一個十字（板書常見的簡筆鐘）。"""
        self.circle(ax, x, y, r, 1.5)
        if plus:
            self.line(ax, [(x, y - 0.65 * r), (x, y + 0.65 * r)], 1.3)
            self.line(ax, [(x - 0.65 * r, y), (x + 0.65 * r, y)], 1.3)
        else:
            self.line(ax, [(x, y - r), (x, y - r - 3)], 1.5)
            self.line(ax, [(x, y), (x + 0.5 * r, y - 0.45 * r)], 1.3)

    def ruler(self, ax, x0, x1, y, h=12, ticks=(), labels=(), k=2):
        """尺：平行四邊形加刻度；ticks 是刻度 x 位置，labels 對應的字（寫在刻度上方）。"""
        self.skew(ax, x0, y, x1, y + h, k)
        for i, tx in enumerate(ticks):
            self.line(ax, [(tx, y - 4), (tx, y + 5)], 1.3)
            if i < len(labels):
                self.text(ax, tx - 4, y - 8, labels[i], 14)

    def airplane(self, ax, cx, cy, s=1.0):
        """俯視的簡筆飛機：一個橫橢圓機身＋兩對細長機翼。"""
        for dx, dy in ((-7, -21), (8, -21), (-18, 21), (-3, 21)):
            self.ellipse(ax, cx + dx * s, cy + dy * s, 7 * s, 28 * s, angle=-18, lw=1.5)
        self.ellipse(ax, cx, cy, 52 * s, 17 * s)

    def dots(self, ax, pts, r=4):
        for x, y in pts:
            self.circle(ax, x, y, r)


class Timeline:
    """白板逐步長出來：每個元素記下出現（和擦掉）的時間，可畫任一時刻、做 GIF、裁出某一段。"""

    sec = staticmethod(sec)

    def __init__(self, board: Board):
        self.b = board
        self.items = []

    def add(self, key, t, sec=0, end=None):
        def deco(f):
            self.items.append(dict(key=key, t=t, end=end, sec=sec, draw=f))
            return f
        return deco

    def alive(self, e, tsec):
        return sec(e["t"]) <= tsec and (e["end"] is None or tsec < sec(e["end"]))

    def draw_state(self, ax, tsec, only=None):
        self.b.setup(ax)
        for e in self.items:
            if self.alive(e, tsec) and (only is None or e["sec"] in only):
                e["draw"](ax)

    def events(self):
        return sorted({sec(e["t"]) for e in self.items} | {sec(e["end"]) for e in self.items if e["end"]})

    def check_shots(self, have_secs):
        """每個出現／擦掉的時間都要在 have_secs（截圖時間的集合）裡。"""
        for e in self.items:
            assert sec(e["t"]) in have_secs, f"{e['key']} 的時間 {e['t']} 沒有對應的截圖"
            if e["end"]:
                assert sec(e["end"]) in have_secs and sec(e["end"]) > sec(e["t"]), e["key"]

    def save_png(self, out, tsec=10 ** 9, width_in=15.4, dpi=130):
        fig, ax = self.b.figure(width_in, dpi)
        self.draw_state(ax, tsec)
        fig.savefig(out, facecolor="white")
        plt.close(fig)

    def crop_section(self, k, at, out, pad=30, width_in=15.4, dpi=130):
        """只量第 k 段元素的外框，再裁出 at 時刻整面白板的那一塊。"""
        fig, ax = self.b.figure(width_in, dpi)
        tsec = sec(at) if isinstance(at, str) else at
        self.draw_state(ax, tsec, only={k})
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        boxes = [a.get_window_extent(r) for a in ax.patches + ax.lines + ax.texts]
        x0 = min(b.x0 for b in boxes); x1 = max(b.x1 for b in boxes)
        y0 = min(b.y0 for b in boxes); y1 = max(b.y1 for b in boxes)
        self.draw_state(ax, tsec)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        H = img.height
        img.crop((max(0, int(x0) - pad), max(0, int(H - y1) - pad), min(img.width, int(x1) + pad), min(H, int(H - y0) + pad))).save(out)
        plt.close(fig)

    def save_gif(self, out, caption=None, width_in=15.4, dpi=83, hold_ms=1400, last_ms=5000, colors=64):
        """每個出現／擦掉的時刻一格。caption(t, new, gone) 回傳該格下方字幕（None 不加字幕列）。"""
        h_board = width_in * (self.b.y1 - self.b.y0) / (self.b.x1 - self.b.x0)
        cap_h = 0.13 if caption else 0.0
        fig = plt.figure(figsize=(width_in, h_board / (1 - cap_h)), dpi=dpi)   # 白板部分和靜態圖同尺寸，字的相對大小才一致
        ax = fig.add_axes([0, cap_h, 1, 1 - cap_h])
        cap = fig.add_axes([0, 0, 1, cap_h]) if caption else None
        frames = []
        for t in self.events():
            self.draw_state(ax, t)
            if cap is not None:
                new = [e for e in self.items if sec(e["t"]) == t]
                gone = [e for e in self.items if e["end"] and sec(e["end"]) == t]
                cap.cla(); cap.axis("off"); cap.set_xlim(0, 1); cap.set_ylim(0, 1)
                cap.add_patch(plt.Rectangle((0, 0), 1, 1, color="#eef2f8"))
                cap.text(0.012, 0.5, caption(t, new, gone), va="center", fontsize=17, color="#222")
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)
        pal = [f.quantize(colors=colors, method=Image.MEDIANCUT) for f in frames]
        pal[0].save(out, save_all=True, append_images=pal[1:], duration=[hold_ms] * (len(pal) - 1) + [last_ms],
                    loop=0, optimize=True)
        return len(frames)


def shot_times(folder, pattern=r" (\d+)-(\d+) screenshot.*\.png$"):
    """截圖資料夾 → {秒: [檔名,...]}；預設檔名像「… 12-34 screenshot.png」（12 分 34 秒）。"""
    out = {}
    for n in os.listdir(folder):
        m = re.search(pattern, n)
        if m:
            out.setdefault(int(m.group(1)) * 60 + int(m.group(2)), []).append(n)
    return out


def _gallery(path):
    b = Board(0, 900, 0, 330)
    fig, ax = b.figure(width_in=12, dpi=100)
    b.text(ax, 20, 40, "Board.text / row / sub / vec", 18)
    b.sub(ax, 20, 80, "C", "front", "= c − v", 18)
    b.row(ax, 20, 115, [("(c − v)δt", 16, 0), ("1", 10, 4), ("= L/2", 16, 0)])
    b.vec(ax, 230, 80, "|v|", 18)
    b.brace(ax, 330, 55, 115); b.text(ax, 345, 78, "x′ = x − vt", 17); b.text(ax, 345, 110, "t′ = t", 17)
    b.man(ax, 40, 200, 40); b.man(ax, 90, 200, 40, arms="out"); b.man(ax, 140, 200, 40, arms="reach"); b.man(ax, 190, 200, 40, halo=True)
    b.train(ax, 240, 150, 300, 200, v="v"); b.train(ax, 340, 150, 395, 200, v="u", skewed=True)
    b.clock(ax, 450, 175, 12); b.clock(ax, 485, 175, 12, plus=True)
    b.airplane(ax, 560, 175)
    b.ruler(ax, 620, 760, 180, ticks=(660, 690), labels=("2", "3")); b.blob(ax, 690, 175, 85, 40)
    b.bracket(ax, 30, 120, 250, "L/2"); b.arrow(ax, 160, 250, 210, 250); b.arrow(ax, 230, 250, 280, 230, rad=0.3)
    b.dots(ax, [(330, 245), (350, 260), (370, 240)])
    for x, name in ((20, "man ×4"), (240, "train ×2"), (440, "clock ×2"), (540, "airplane"), (630, "ruler + blob"), (20, "")):
        if name:
            ax.text(x, 228 if x > 30 else 228, name, fontsize=9, color="#888")
    ax.text(30, 290, "bracket / arrow / dots", fontsize=9, color="#888")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sketch_gallery.png")
    _gallery(out)
    assert sec("1:02") == 62 and sec("1:00:00") == 3600
    print("✔ 已輸出", out)
