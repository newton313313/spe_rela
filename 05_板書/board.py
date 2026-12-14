r"""復現「基礎狹義相對論 1」的板書（依 ../00_shot/1 的影片截圖重畫）。

課堂用的是一面可以無限延伸的電子白板，講者邊講邊往右下方加東西，從頭到尾沒有擦掉整面，
只擦過幾個臨時的小圖。本程式把每個板書元素重畫成手寫風格的向量圖，並記下它最早出現在哪一張截圖，
輸出（都在本資料夾）：

    板書_全貌.png        課程結束時整面白板的樣子（不含中途擦掉的臨時小圖）
    板書_逐步.gif        白板依截圖時間一步步長出來，下方字幕說明每一步在講什麼
    img/sec_NN.png       每一段板書的復現圖
    板書復現.html        每段左邊是截圖、右邊是復現，附出現時間、對應逐字稿與說明

座標單位約等於 22:59 那張截圖（848×480）的像素，y 軸向下；右半部的位置由 38:25、46:30、47:36 等截圖換算。
截圖檔名裡的時間是影片播放器的時間，比逐字稿的字幕時間晚約 0–50 秒，所以每段另外標了對應的逐字稿段落。

火柴人、車廂、碼錶、下標字、白板時間軸等圖元來自同資料夾的 sketch.py。

執行（在本資料夾）：python board.py
"""
import os
import re
import sys

MATHPOT_TOOLS = os.path.dirname(os.path.abspath(__file__))   # sketch.py 附在本資料夾
sys.path.insert(0, MATHPOT_TOOLS)
from sketch import Board, Timeline, sec, shot_times  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(os.path.dirname(HERE), "00_shot", "1")
X0, X1, Y0, Y1 = 40, 1580, 15, 575   # 白板範圍
B = Board(X0, X1, Y0, Y1)
TL = Timeline(B)

# 板書元素用的短名字（都是 sketch.Board 的方法）
T, L, A, BOX, SKEW, MAN, CLOCK, ROW = B.text, B.line, B.arrow, B.box, B.skew, B.man, B.clock, B.row


def SUB(ax, x, y, base, sub, rest, size=17):
    B.sub(ax, x, y, base, sub, rest, size)


def shot_file(mmss):
    m, s = mmss.split(":")
    return os.path.join(SHOTS, f"基礎狹義相對論 Introduction to Special Relativity 1 {int(m)}-{int(s)} screenshot.png")


# ---------- 板書元素 ----------
# 每個元素：@el(代號, 出現的截圖時間, 所屬段落, end=擦掉的截圖時間)


def el(key, t, sec_id, end=None):
    return TL.add(key, t, sec=sec_id, end=end)


E = TL.items


@el("title", "0:31", 1)
def _(ax):
    T(ax, 75, 58, "Special relativity.", 21)


@el("ether", "0:50", 1)
def _(ax):
    T(ax, 322, 64, "ether", 21)
    L(ax, [(300, 76), (410, 71)])
    L(ax, [(417, 71), (420, 71)], 2)


@el("galileo", "3:07", 2)
def _(ax):
    T(ax, 80, 131, "Gallileo", 19)


@el("train_v1", "3:13", 2)
def _(ax):
    BOX(ax, 230, 125, 262, 151)
    MAN(ax, 245, 148, 18)
    A(ax, 262, 138, 281, 138)
    T(ax, 283, 142, "v", 15)


@el("watch_small", "3:36", 2)
def _(ax):
    B.circle(ax, 243, 157, 2.8, 1.3)


@el("gal_x", "3:42", 2)
def _(ax):
    T(ax, 125, 190, "x' =  x - vt", 21)


@el("gal_t", "3:47", 2)
def _(ax):
    T(ax, 125, 232, "t'  =  t", 21)


@el("watch", "4:04", 2)
def _(ax):
    CLOCK(ax, 352, 154, 8)


@el("gal_brace", "4:53", 2)
def _(ax):
    t = np.linspace(0, 1, 60)
    xs = 100 + 4 * np.cos(np.pi * t * 2) ** 2 - 6 * np.exp(-((t - 0.5) / 0.05) ** 2)
    L(ax, np.c_[xs, 172 + 64 * t], 1.5)


@el("ether_wind", "6:03", 3)
def _(ax):
    SKEW(ax, 522, 70, 632, 108, 4)
    MAN(ax, 541, 102, 22, arms="reach", lean=0.15)
    A(ax, 552, 80, 575, 80)
    T(ax, 578, 84, "v", 14)
    A(ax, 552, 92, 590, 98)
    T(ax, 590, 106, "c", 14)
    A(ax, 590, 116, 548, 116)
    L(ax, [(632, 108), (628, 120)])


@el("c_front", "6:03", 3)
def _(ax):
    SUB(ax, 475, 160, "C", "front", "=  c - v", 21)


@el("c_back", "6:21", 3)
def _(ax):
    SUB(ax, 465, 204, "C", "back", "=  c + v", 21)


@el("train_v2", "15:11", 4)
def _(ax):
    BOX(ax, 187, 287, 240, 326)
    MAN(ax, 210, 323, 26)
    A(ax, 240, 306, 257, 306)
    T(ax, 260, 310, "v", 15)


@el("ground_man", "15:11", 4)
def _(ax):
    MAN(ax, 138, 402, 26)


@el("train_a", "15:37", 4)
def _(ax):
    BOX(ax, 430, 228, 487, 270)
    MAN(ax, 452, 264, 30, arms="out")
    A(ax, 487, 257, 506, 257)
    MAN(ax, 386, 296, 24)
    A(ax, 404, 298, 436, 270, rad=0.25)


@el("train_a_v", "15:37", 4, end="17:01")
def _(ax):
    T(ax, 509, 262, "v", 15)


@el("train_a_a", "17:01", 4)
def _(ax):
    T(ax, 509, 262, "a", 15)


@el("airplane", "16:09", 4)
def _(ax):
    B.airplane(ax, 428, 161)


@el("train_u", "16:09", 4)
def _(ax):
    SKEW(ax, 573, 234, 619, 278, 5)
    MAN(ax, 596, 274, 30, lean=-0.2)
    A(ax, 624, 261, 641, 261)
    T(ax, 644, 266, "u", 15)


@el("maxwell", "20:29", 5)
def _(ax):
    T(ax, 680, 111, "maxwell", 20)


@el("sim_train", "24:15", 6)
def _(ax):
    BOX(ax, 302, 343, 365, 397)
    MAN(ax, 333, 393, 34, arms="out")
    A(ax, 325, 368, 306, 368)
    A(ax, 341, 368, 361, 368)


@el("sim_half", "24:41", 6)
def _(ax):
    L(ax, [(302, 402), (362, 402)])
    T(ax, 300, 428, "L/2", 13)
    T(ax, 337, 428, "L/2", 13)


@el("sim_line", "25:17", 6)
def _(ax):
    L(ax, [(452, 437), (452, 470)])
    A(ax, 443, 480, 463, 480)
    T(ax, 465, 484, "v", 13)
    MAN(ax, 487, 470, 22, arms="out")
    A(ax, 480, 456, 461, 456)
    A(ax, 494, 456, 515, 456)
    T(ax, 512, 450, "c", 13)
    L(ax, [(548, 442), (548, 472)])
    A(ax, 548, 458, 565, 458)
    T(ax, 567, 462, "v", 13)
    L(ax, [(497, 482), (531, 482)])
    L(ax, [(497, 478), (497, 486)], 1.2)
    L(ax, [(531, 478), (531, 486)], 1.2)
    T(ax, 504, 503, "L/2", 14)


@el("sim_eq", "26:19", 6)
def _(ax):
    T(ax, 556, 376, "δt =  L/2 + vδt", 20)


@el("sim_eq2", "26:19", 6)
def _(ax):
    L(ax, [(624, 436), (621, 428), (624, 420)], 1.3)
    ROW(ax, 628, 436, [("(c - v)δt", 16, 0), ("1", 10, 4), ("= L/2", 16, 0)], gap=1)
    L(ax, [(624, 462), (621, 454), (624, 446)], 1.3)
    ROW(ax, 628, 462, [("(c + v)δt", 16, 0), ("2", 10, 4), ("= L/2", 16, 0)], gap=1)


@el("three_clocks", "30:41", 6)
def _(ax):
    for x in (312, 338, 364):
        CLOCK(ax, x, 328, 11, plus=True)


@el("runner_000", "30:41", 7)
def _(ax):
    MAN(ax, 318, 557, 30, lean=0.1)
    T(ax, 330, 556, "000", 26)


@el("snapshot", "30:41", 7)
def _(ax):
    T(ax, 790, 256, "Snapshot", 21)


@el("snap_circle", "31:24", 7)
def _(ax):
    t = np.linspace(0, 2 * np.pi, 120)
    B.curve(ax, 888 + 64 * np.cos(t) + 6 * np.sin(2 * t), 322 + 36 * np.sin(t) - 6 * np.cos(t) ** 2)
    SKEW(ax, 858, 348, 938, 360, 2)
    MAN(ax, 866, 349, 22, arms="out")
    for x, lab in ((898, "2"), (918, "3")):
        L(ax, [(x, 344), (x, 353)], 1.3)
        T(ax, x - 4, 340, lab, 14)


@el("leibniz_3", "32:27", 8, end="33:38")
def _(ax):
    for x, y in ((1028, 192), (995, 237), (1058, 247)):
        B.circle(ax, x, y, 4)


@el("leibniz_more", "32:57", 8, end="33:38")
def _(ax):
    for x, y in ((1118, 293), (990, 334), (1071, 346), (1029, 409), (974, 479), (1064, 481)):
        B.circle(ax, x, y, 3.5)


@el("x_of_t", "34:25", 9)
def _(ax):
    T(ax, 980, 210, "x(t)", 20)


@el("ruler2", "37:21", 10)
def _(ax):
    SKEW(ax, 858, 381, 982, 399, 3)


@el("ruler2_labels", "38:25", 10)
def _(ax):
    L(ax, [(928, 377), (926, 388)], 1.3)
    T(ax, 931, 376, "2", 14)
    T(ax, 848, 418, "0", 14)


@el("trans_axis", "39:48", 11)
def _(ax):
    L(ax, [(1186, 133), (1205, 133)])
    A(ax, 1196, 133, 1219, 133)
    T(ax, 1224, 140, "x", 16)


@el("trans_v", "39:48", 11, end="46:30")
def _(ax):
    T(ax, 1227, 122, "v", 13)


@el("trans_absv", "46:30", 13)
def _(ax):
    T(ax, 1222, 120, "|v|", 15)
    A(ax, 1227, 103, 1240, 103, lw=1.2)


@el("trans_box", "39:48", 11)
def _(ax):
    T(ax, 1095, 196, "I", 19)
    BOX(ax, 1128, 167, 1200, 217, 3)


@el("trans_dx", "39:48", 11, end="40:44")
def _(ax):
    L(ax, [(1137, 228), (1193, 228)])
    T(ax, 1150, 248, "Δx", 15)
    MAN(ax, 1168, 330, 24)


@el("trans_chalk", "40:44", 11)
def _(ax):
    MAN(ax, 1172, 210, 30, arms="reach")
    BOX(ax, 1098, 241, 1238, 271, r=12)
    L(ax, [(1150, 253), (1306, 253)])
    L(ax, [(1186, 247), (1186, 262)], 2.2)
    L(ax, [(1215, 249), (1215, 262)], 1.3)
    MAN(ax, 1150, 360, 24, arms="reach")
    t = np.linspace(0, 1, 80)
    xs = 1160 + 35 * np.sin(np.pi * t) ** 1.2 * (1 - t) + 22 * t
    ys = 352 - 160 * t
    B.curve(ax, xs, ys, 1.5)


@el("circle_arc", "42:23", 12, end="43:26")
def _(ax):
    t = np.linspace(0, 1, 60)
    xs = 1514 + 12 * np.sin(np.pi * t * 0.9) - 38 * t ** 1.6
    ys = 214 + 98 * t
    B.curve(ax, xs, ys)
    A(ax, xs[25], ys[25], xs[27], ys[27])
    A(ax, xs[-3], ys[-3], xs[-1], ys[-1])


@el("god", "42:23", 12)
def _(ax):
    MAN(ax, 1338, 156, 40, lean=-0.05, halo=True)


@el("isotropy", "43:26", 13)
def _(ax):
    T(ax, 1400, 182, "isotropy", 20)
    L(ax, [(1396, 207), (1504, 206)])


# ---------- 段落：截圖代表、對應逐字稿、說明 ----------
SECTIONS = {
    1: ("標題與以太", "0:50", "00:00:01–00:01:29",
        "一開始寫下課名 Special relativity，再寫 ether（以太）並畫底線：歷史上狹義相對論的問題，從「光在以太中傳播」開始。"),
    2: ("伽利略轉換與碼錶", "4:56", "00:02:23–00:04:22",
        "Galileo 旁邊畫一節以速度 v 前進的火車，車裡有人；下方寫伽利略轉換 x′ = x − vt、t′ = t，再用大括號括起來。右邊的小圓是碼錶，對應「車上的人死時按停碼錶，月台的人也同時按下」的故事。板書把 Galileo 拼成 Gallileo，這裡照寫。"),
    3: ("以太風：去程 c − v、回程 c + v", "6:21", "00:04:55–00:05:41",
        "框裡是跟著火車前進（速度 v）的人往前射出光（c），框下往左的箭頭是迎面吹來的以太風；右邊寫下去程光速 C_front = c − v、回程光速 C_back = c + v。"),
    4: ("慣性系：火車、飛機與加速度", "17:01", "00:15:03–00:18:34",
        "左下是月台上的人與以速度 v 前進的火車；中間一列火車原本標 v，後來改成 a（加速度），月台上的人用箭頭指著它，問到底誰在加速；右邊是以速度 u 前進的另一列火車，上方的兩對長橢圓加一個橫橢圓推測是飛機（俯視），對應「火車上的人看到飛機上的人等速移動，可以推兩次」。"),
    5: ("Maxwell 方程", "20:29", "00:18:55–00:20:40",
        "在以太風圖右邊寫 maxwell，談物理定律的形式：不引入相對性原理，火車上的 Maxwell 方程就得修改。"),
    6: ("同時性的相對性：火車中點射出兩道光", "34:25", "00:24:09–00:26:45",
        "火車中間的人往兩邊射光，兩邊各 L/2；右邊是月台上看到的情形：車尾以 v 靠近、車頭以 v 逃走，列式 δt = L/2 + vδt，以及 (c − v)δt₁ = L/2、(c + v)δt₂ = L/2。火車上方三個圓是三個碼錶（中間的人和車頭、車尾各一個）。口頭講的是 c δt = L/2 + v δt，截圖裡看不到最前面的 c，這裡照截圖寫。"),
    7: ("事件快照 Snapshot", "31:24", "00:29:52–00:31:55",
        "寫下 Snapshot，用圓圈圈起「跑者跑到尺上刻度 3」那一刻的快照。左下的跑者與「000」看不太清楚，推測是碼錶讀數，對應「時間的起點是 0 秒還是 100 秒沒有意義」。"),
    8: ("萊布尼茨的三顆球與時間之箭（臨時）", "32:57", "00:32:05–00:32:37",
        "在右邊點了三顆小球，講萊布尼茨「三顆球動了又回到原位，時間有流逝嗎」；接著又點了更多小點，講「全宇宙的分子倒過來走」。這些點在 33:38 之前就擦掉了。"),
    9: ("x(t)", "34:25", "00:33:11–00:33:43",
        "寫下 x(t)：任何粒子的運動都可以用我手上碼錶的時間 t 當參數來描述。"),
    10: ("尺的刻度比對（0 對 0）", "38:25", "00:37:09–00:38:07",
         "在快照的尺下面再畫一把尺，左端標 0，刻度 2 標在上方：兩把尺 0 對 0 時拍快照，比較刻度，說的是「尺的刻度縮短」。"),
    11: ("橫向尺度：玻璃上的兩條粉筆線", "40:44", "00:38:38–00:40:36",
         "火車往 x 方向以 v 前進。先在車廂下標 Δx（後來擦掉），再畫車上的人和月台上的人都伸手在玻璃上畫粉筆線：若 y、z 方向會縮放，比較兩條線的高低就能分出誰在動。左邊的 I 推測代表玻璃板。"),
    12: ("空間的均勻性：神明與圓周運動", "43:26", "00:41:17–00:42:13",
         "頭上有光環的小人是「神明要你往這邊動」的比喻：空間若有特別的方向，就不均勻。右邊的弧形箭頭講「月台上的人看起來做圓周運動，就會讓某個方向變特別」，這個弧在 43:26 前擦掉。"),
    13: ("各向同性 isotropy 與速度的量值", "46:30", "00:42:40–00:43:48",
         "寫下 isotropy 並畫底線：各向同性保證速度不會轉彎；x 軸上方的 v 改寫成 |v⃗|，講「速度的量值也不能改變，否則能量會無止境增加」。"),
}


def check():
    """畫圖前的核對：每個元素都有截圖為證，時間合理，段落都有說明。"""
    have = set(shot_times(SHOTS))
    TL.check_shots(have)
    assert all(e["sec"] in SECTIONS for e in E)
    for k, (_, rep, ts, _) in SECTIONS.items():
        assert sec(rep) in have, f"段落 {k} 的代表截圖 {rep} 不存在"
        a, b = ts.split("–")
        assert a < b and b <= "00:49:57"
        firsts = [sec(e["t"]) for e in E if e["sec"] == k]
        assert firsts and sec(rep) >= min(firsts), f"段落 {k} 的代表截圖早於它的第一個元素"
    # 段落依出現順序編號
    order = [min(sec(e["t"]) for e in E if e["sec"] == k) for k in sorted(SECTIONS)]
    assert order == sorted(order), order
    print(f"✔ {len(E)} 個板書元素、{len(SECTIONS)} 段，全部有截圖為證，段落依出現順序排列")


def render_full():
    TL.save_png(os.path.join(HERE, "板書_全貌.png"))


def render_sections():
    os.makedirs(os.path.join(HERE, "img"), exist_ok=True)
    for k, (_, rep, _, _) in SECTIONS.items():
        TL.crop_section(k, rep, os.path.join(HERE, "img", f"sec_{k:02d}.png"))


def render_gif():
    def caption(t, new, gone):
        k = (new or gone)[0]["sec"]
        mm, ss = divmod(t, 60)
        name = SECTIONS[k][0] + ("（擦掉臨時小圖）" if gone and not new else "")
        return f"截圖 {mm}:{ss:02d}｜{name}｜逐字稿 {SECTIONS[k][2]}"
    n = TL.save_gif(os.path.join(HERE, "板書_逐步.gif"), caption)
    print(f"已輸出 板書_逐步.gif（{n} 格）")


PAGE_CSS = """
  body { margin: 0 auto; max-width: 64em; padding: 1.5em 1.2em 3em; font-family: "Microsoft JhengHei", "Noto Sans CJK TC", sans-serif; line-height: 1.75; color: #1a1a1a; }
  h1 { font-size: 1.6em; } h2 { font-size: 1.2em; margin-top: 2.2em; border-bottom: 1px solid #dde3ec; padding-bottom: 0.2em; }
  .meta { font-size: 0.88em; color: #555; }
  .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 0.8em; align-items: start; margin: 0.6em 0; }
  .pair figure { margin: 0; } .pair img, .wide img { width: 100%; height: auto; border: 1px solid #dde3ec; border-radius: 4px; background: #fff; }
  figcaption { font-size: 0.8em; color: #777; }
  .wide { margin: 1em 0; }
  .pair figure + figure img { max-height: 20em; object-fit: contain; }
  @media (max-width: 700px) { .pair { grid-template-columns: 1fr; } }
"""


def render_html():
    import html as H
    parts = [f'<!DOCTYPE html>\n<html lang="zh-Hant">\n<head>\n<meta charset="utf-8">\n'
             f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>基礎狹義相對論 1｜板書復現</title>\n'
             f'<style>{PAGE_CSS}</style>\n</head>\n<body>\n<h1>基礎狹義相對論 1｜板書復現</h1>\n'
             '<p>課堂用的是一面可以無限延伸的電子白板。本頁依影片截圖（<code>../00_shot/1</code>）把板書重畫成手寫風格的向量圖：'
             '左邊是截圖，右邊是同一時刻的復現。截圖時間是影片播放器的時間，比逐字稿的字幕時間晚約 0–50 秒，所以每段另外標出對應的逐字稿段落。'
             '看不清楚或推測的地方，在說明裡註明。</p>\n'
             '<div class="wide"><img src="板書_全貌.png" alt="板書全貌的復現"><figcaption>課程結束時整面白板的復現（不含中途擦掉的臨時小圖）</figcaption></div>\n'
             '<div class="wide"><img src="板書_逐步.gif" alt="板書逐步出現的動畫" loading="lazy"><figcaption>白板依截圖時間逐步長出來</figcaption></div>\n']
    for k, (name, rep, ts, note) in SECTIONS.items():
        shot = os.path.relpath(shot_file(rep), HERE).replace(os.sep, "/")
        firsts = sorted({e["t"] for e in E if e["sec"] == k}, key=sec)
        parts.append(f'<h2 id="s{k:02d}">{k:02d}　{H.escape(name)}</h2>\n'
                     f'<p class="meta">截圖時間 {", ".join(firsts)}｜對照截圖 {rep}｜逐字稿 {ts}</p>\n'
                     f'<div class="pair"><figure><img src="{H.escape(shot)}" alt="截圖 {rep}" loading="lazy"><figcaption>截圖 {rep}（原圖）</figcaption></figure>'
                     f'<figure><img src="img/sec_{k:02d}.png" alt="復現 {H.escape(name)}" loading="lazy"><figcaption>復現（只裁出本段）</figcaption></figure></div>\n'
                     f'<p>{H.escape(note)}</p>\n')
    parts.append('</body>\n</html>\n')
    out = os.path.join(HERE, "板書復現.html")
    open(out, "w", encoding="utf8", newline="\n").write("".join(parts))
    srcs = re.findall(r'<img src="([^"]+)"', "".join(parts))
    assert all(os.path.exists(os.path.join(HERE, H.unescape(x))) for x in srcs), "網頁裡有圖片不存在"
    print(f"已輸出 板書復現.html（{len(srcs)} 張圖都存在）")


if __name__ == "__main__":
    check()
    render_full()
    render_sections()
    render_gif()
    print("已輸出 板書_全貌.png 與 img/sec_01–13.png")
    render_html()
