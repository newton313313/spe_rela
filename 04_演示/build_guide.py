"""產生「逐字稿與演示導讀」網頁：第三版逐字稿 + 25 支演示 GIF。

做法：讀 ../01_逐字稿/狹義相對論1_完整逐字稿_行文版_第三版.html，逐字稿正文一字不改、順序不動，
只在講者講到某件事的段落之後插入對應的 GIF、一行「看什麼」，以及需要時的小字「轉錄者註」。
輸出到 ../狹義相對論1_逐字稿與演示導讀.html，GIF 用相對路徑 04_演示/rNN_*.gif，所以網頁要和 04_演示 放在一起。

另外把 ../05_板書 的 13 段板書復現插在講完該段內容的段落之後，開頭放板書逐步動畫（段落表讀自 05_板書/board.py）。

執行（在本資料夾）：python build_guide.py
"""
import html
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "01_逐字稿", "狹義相對論1_完整逐字稿_行文版_第三版.html")
OUT = os.path.join(ROOT, "狹義相對論1_逐字稿與演示導讀.html")

# (插在哪一段之後, 檔名主幹, 標題, 看什麼, 轉錄者註或 None)
DEMOS = [
    ("00:01:29", "r01_ether_fluctuation", "以太若會波動，世界就像哈哈鏡",
     "左邊是緻密的以太（密度只波動 0.01%），格子和笑臉幾乎不變；右邊密度波動 3%，透過它看到的影像就扭曲變形。",
     "這是把講者的定性說法畫成模型：光速 = c/n，n 隨以太密度波動。"),
    ("00:04:22", "r02_galilean_stopwatch", "伽利略轉換與兩個碼錶",
     "火車上的人亂走一通，6 秒時心臟病發；車上與月台的碼錶同時停在同一個讀數。下方兩張圖是月台看到的 x 與車上記的 x′。",
     None),
    ("00:05:41", "r03_ether_wind_round_trip", "以太風下的光：去程 c − v、回程 c + v",
     "上排沒有以太風，下排有。有風時光往前追車頭較慢、回車尾較快，但往返總時間比無風時長。",
     "講者說「回來的那個時間叫做 c+v」，c + v 其實是回程的速度，回程時間是 L/(c + v)。"),
    ("00:06:26", "r04_michelson_morley", "Michelson–Morley：以太說預測條紋會隨儀器轉動移動",
     "干涉儀轉一圈，以太說預測條紋位置隨 cos 2θ 擺動（紅線），實驗結果（綠帶）幾乎不動。",
     "講者描述的是光被以太風往側邊吹歪的變體；動畫畫的是原始的兩臂垂直設計，物理相同。"),
    ("00:07:35", "r05_contraction_hypothesis", "收縮假說：順風臂縮短，條紋就不動",
     "左邊不收縮，兩臂往返時間不同；右邊順風方向縮成 √(1 − v²/c²) 倍，任何角度兩臂時間都相等。",
     "這就是 Lorentz–FitzGerald 收縮假說。"),
    ("00:11:42", "r06_two_theories", "兩種理論，同一個預測",
     "「以太 + 收縮」與「沒有以太、光速不變」兩條預測曲線完全重合，實驗分不出來；右側列出各自需要的假設。",
     "要讓以太說在所有實驗都和相對論一致，除了長度收縮還需要時鐘變慢（Kennedy–Thorndike 實驗）；動畫只比較 Michelson–Morley 實驗。"),
    ("00:12:24", "r07_maxwell_light_speed", "Maxwell 方程給出光速 c = 1/√(μ₀ε₀)",
     "左邊是互相垂直的 E、B 電磁波；右邊直接數值解 Maxwell 方程，脈衝在真空跑 1.00c、在介質中跑 0.50c。",
     "講者說可以從 Maxwell 方程推出光速不變，但課堂上沒有展開；動畫用數值解代替推導。"),
    ("00:13:47", "r08_who_is_moving", "到底是誰在動？",
     "前半段用月台系看（火車往右），後半段用火車系看（月台往左）；兩邊的鐘擺一模一樣，分不出誰在動。",
     "動畫裡的長度照相對論縮短，這是第 12 節才講到的效應。"),
    ("00:14:35", "r09_twin_paradox", "雙生子悖論：誰比較年輕？",
     "時空圖上留在地球的人走直線，旅行者走折線；右邊長條是兩人各自手錶走過的時間，回來時旅行者比較年輕。",
     "兩人不對稱的原因是旅行者折返時有加速度，不是一直待在同一個慣性系。"),
    ("00:18:34", "r10_inertial_frame_test", "誰才是慣性系？看懸吊的小球",
     "情況 A 火車向前加速、情況 B 月台向後加速，兩人的相對運動完全相同；但只有真正在加速的那一邊，懸吊小球會偏斜。",
     "講者的判準是「測不到沒有力源的力」；動畫用懸吊小球（加速度計）把它具體化，偏角 tanθ = a/g。"),
    ("00:19:17", "r11_wave_equation_forms", "同一個光脈衝，三種描述",
     "上：月台系，光往兩邊都以 c 跑。中：用伽利略轉換換到火車系，變成 c − v 和 c + v，方程的形式變了。下：用洛侖茲轉換，仍然是 ±c。",
     None),
    ("00:22:35", "r12_left_right_relative", "前後左右是相對的，距離是絕對的",
     "A 轉身時，B 在 A 的前方、左方分量一直變，但兩人的距離不變；A 說 B 在左邊，C 說 B 在右邊。",
     "相對論裡的類比：座標隨觀察者改變，時空間隔不變（見本頁後面的 r24）。"),
    ("00:26:45", "r13_train_simultaneity", "同時性是相對的：火車中點射出兩道光",
     "上：火車系，兩道光同時到達車頭和車尾。下：月台系，車尾先被打到，車頭後被打到。",
     "講者把 L/2 當成月台系裡中點到車頭的距離，沒有算長度縮短；正確是 L/(2γ)。圖下方也列出講者版本的數字，兩者結論相同：車尾先到。"),
    ("00:27:20", "r14_simultaneity_lines", "同時線會傾斜",
     "時空圖上，火車系的「同時」是一條傾斜的直線，斜率等於速度；在月台上同時的兩個事件 P、Q，在火車上不同時。",
     None),
    ("00:31:13", "r15_event_snapshot", "事件快照：時間把事件排先後、區隔開",
     "跑者沿尺跑到刻度 3；從 0 秒起算和從 100 秒起算的兩個時鐘，量到的時間差一樣。下方兩張圖是月台系與火車系各自的「快照」，拍到的事件不同。",
     None),
    ("00:32:05", "r16_leibniz_relational_time", "萊布尼茨：時間是事物的相對關係？",
     "三顆球動了又回到原本的相對位置，「構形距離」回到 0；但整組已經在空間中漂移，絕對位置不同。",
     None),
    ("00:32:37", "r17_time_arrow", "時間之箭：力學可以倒帶，熵不會",
     "左：少數粒子把速度反向，就倒帶回原狀。中、右：大量粒子擴散，熵只增不減。",
     "力學方程本身可逆，時間的方向來自大量粒子的統計（熵增加），這是熱力學第二定律的觀點。"),
    ("00:35:37", "r18_light_clock", "光鐘：移動的時鐘走得比較慢",
     "左邊靜止光鐘上下彈；右邊移動光鐘的光走鋸齒斜線，路徑較長，每次滴答要 γ 倍的時間。",
     "講者說「gamma 小於 1 是一個縮減率」。標準定義是 γ = 1/√(1 − v²/c²) ≥ 1，他說的小於 1 的縮減率是 1/γ。"),
    ("00:36:10", "r19_reciprocal_dilation", "時鐘變慢是相互的",
     "左：A 用自己的同時線（水平）看，B 的鐘慢。右：B 用自己的同時線（傾斜）看，A 的鐘慢。兩邊的比例都是 1/γ。",
     None),
    ("00:37:09", "r20_ruler_ticks", "是尺的刻度縮短：0 對 0 的事件快照",
     "火車上的尺滑過月台的尺，在兩把尺 0 對 0 的那一刻拍快照，火車尺的刻度間距縮成 1/γ。",
     "以 v = 0.6c 為例，火車尺的刻度 3 落在月台尺的 2.4；講者說的「原本在 2 的地方」是約略的說法。"),
    ("00:40:36", "r21_transverse_chalk", "橫向尺度不會改變：兩條粉筆線",
     "假設橫向會縮放 k 倍，月台的人和火車的人會對「誰的線比較高」給出相反的答案，互相矛盾；只有 k = 1 時兩邊一致。",
     None),
    ("00:42:40", "r22_isotropy_no_turn", "空間各向同性：速度不能轉彎",
     "如果轉換會讓速度偏向某個橫向方向，就挑出了一個特別方向；把繞運動方向的所有可能平均起來，橫向分量只剩 0。",
     None),
    ("00:43:48", "r23_uniform_motion_preserved", "等速度換個慣性系仍是等速度",
     "左：洛侖茲轉換把直線世界線變成直線。右：一個假想的非線性轉換把直線扭彎，憑空出現加速度，能量也跟著變。",
     "右圖的動能用非相對論的 ½mu² 只為了比較「固定」與「變化」。"),
    ("00:45:08", "r24_invariant_interval", "座標是相對的，間隔是絕對的",
     "同一批事件換到不同速度的參考系，座標一直移動，但都沿著 t² − x² = 常數 的雙曲線，時空間隔不變。",
     "講者說的「物理形式不變」，在運動學上最直接的體現就是這個間隔不變。"),
    ("00:48:30", "r25_seeing_vs_snapshot", "用眼睛看到的 ≠ 事件快照",
     "一根尺從觀察者旁邊經過：上方是快照長度 L/γ，下方是眼睛「看到」的長度，靠近時拉長、遠離時縮短。",
     "這就是講者說的光從物體傳過來的時間差造成的偏移與歪斜；三維時還會看到物體像轉了一個角度（Terrell 旋轉）。"),
]

CSS = """
    figure.demo { margin: 1.4em 0 1.8em; padding: 0.7em 0.8em 0.6em; background: #f6f8fb;
      border: 1px solid #dde3ec; border-left: 4px solid #4C72B0; border-radius: 6px; }
    figure.demo img { display: block; width: 100%; height: auto; border-radius: 4px; background: #fff; }
    figure.demo figcaption { margin-top: 0.5em; font-size: 0.92em; line-height: 1.6; }
    figure.demo .tag { color: #4C72B0; font-weight: bold; margin-right: 0.4em; }
    figure.demo .watch { color: #333; }
    figure.demo .note { display: block; margin-top: 0.4em; font-size: 0.82em; color: #6b6b6b; }
    figure.demo .note::before { content: "轉錄者註："; font-weight: bold; color: #8a6d3b; }
    figure.demo .files { display: block; margin-top: 0.3em; font-size: 0.78em; color: #888; }
    ol.demo-index { font-size: 0.92em; }
    figure.board { border-left-color: #2e7d6b; background: #f4f9f7; }
    figure.board .tag { color: #2e7d6b; }
    figure.board img { max-height: 26em; object-fit: contain; }
    figure.overview { border-left-color: #2e7d6b; background: #f4f9f7; }
    @media (max-width: 600px) { figure.demo { padding: 0.5em; } }
"""


def figure(i, stem, title, watch, note):
    note_html = f'<span class="note">{html.escape(note)}</span>' if note else ""
    return (f'<figure class="demo" id="{stem[:3]}">\n'
            f'<a href="04_演示/{stem}.gif"><img src="04_演示/{stem}.gif" alt="演示 {stem[:3]}：{html.escape(title)}" loading="lazy"></a>\n'
            f'<figcaption><span class="tag">演示 {stem[:3]}｜{html.escape(title)}</span>'
            f'<span class="watch">{html.escape(watch)}</span>{note_html}'
            f'<span class="files">程式：04_演示/{stem}.py</span></figcaption>\n</figure>')


BOARD_DIR = os.path.join(ROOT, "05_板書")


def load_board():
    """讀 05_板書/board.py 的段落表（名稱、對照截圖、逐字稿範圍、說明）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("board", os.path.join(BOARD_DIR, "board.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SECTIONS


def board_figure(k, name, ts, note):
    end = ts.split("–")[1]
    return (f'<figure class="demo board" id="b{k:02d}">\n'
            f'<a href="05_板書/img/sec_{k:02d}.png"><img src="05_板書/img/sec_{k:02d}.png" alt="板書復現 {k:02d}：{html.escape(name)}" loading="lazy"></a>\n'
            f'<figcaption><span class="tag">板書 {k:02d}｜{html.escape(name)}</span>'
            f'<span class="watch">{html.escape(note)}</span>'
            f'<span class="files">依影片截圖重畫，講到 {ts} 時寫下；和截圖並排對照見 05_板書/板書復現.html#s{k:02d}</span></figcaption>\n</figure>')


def build():
    src = open(SRC, encoding="utf8").read()
    out = src
    for stem in (d[1] for d in DEMOS):
        assert os.path.exists(os.path.join(HERE, stem + ".gif")), stem
    # 頁面標題與開頭說明（逐字稿正文不動）
    out = out.replace("<title>基礎狹義相對論 1｜完整逐字稿・連續行文版・第三版</title>",
                      "<title>基礎狹義相對論 1｜逐字稿與演示導讀</title>", 1)
    out = re.sub(r"(<h1[^>]*>)基礎狹義相對論\s+1｜完整逐字稿（連續行文版・第三版）(</h1>)",
                 r"\1基礎狹義相對論 1｜逐字稿與演示導讀\2", out, count=1)
    intro = ('<p>本頁是第三版逐字稿，正文一字未改、順序不動。講者講到某件事的段落之後，插入一段對應的演示動畫（共 25 段），'
             '附一行「看什麼」。小字「轉錄者註」是整理者的補充或更正，不是講者的話。點動畫可以看原尺寸。</p>\n'
             '<p>綠色框是課堂板書的復現（共 13 段）：依影片截圖把講者在電子白板上寫的東西重畫出來，放在講完那段內容的段落之後。'
             '下面的動畫是整面白板依時間逐步寫出來的過程。</p>\n'
             '<figure class="demo overview" id="board"><a href="05_板書/板書_全貌.png"><img src="05_板書/板書_逐步.gif" alt="板書逐步出現的動畫" loading="lazy"></a>'
             '<figcaption><span class="tag">板書全貌｜白板逐步寫出來的過程</span>'
             '<span class="watch">每一格是一張截圖的時刻，下方字幕標出主題與對應的逐字稿段落；點動畫看課程結束時的全貌圖。</span>'
             '<span class="files">程式：05_板書/board.py</span></figcaption></figure>')
    out, n = re.subn(r"(<blockquote>\s*<p>.*?</p>)", lambda m: m.group(1) + "\n" + intro, out, count=1, flags=re.S)
    assert n == 1
    out = out.replace("</style>", CSS + "  </style>", 1)
    # 在對應段落之後插入演示
    inserted = []
    for i, (ts, stem, title, watch, note) in enumerate(DEMOS, 1):
        pat = re.compile(r'(<p><strong>\[' + re.escape(ts) + r'\]</strong>.*?</p>)', re.S)
        out, n = pat.subn(lambda m: m.group(1) + "\n" + figure(i, stem, title, watch, note), out, count=1)
        assert n == 1, ts
        inserted.append(ts)
    # 板書復現：放在講完那段內容的段落之後（比演示晚插入，所以緊貼段落、排在演示前面）
    for k, (name, rep, ts, note) in BOARD.items():
        end = ts.split("–")[1]
        pat = re.compile(r'(<p><strong>\[' + re.escape(end) + r'\]</strong>.*?</p>)', re.S)
        out, n = pat.subn(lambda m: m.group(1) + "\n" + board_figure(k, name, ts, note), out, count=1)
        assert n == 1, end
    # 文末加演示索引（屬於補充，放在最後，不影響正文順序）
    items = "\n".join(f'<li><a href="#{d[1][:3]}">{d[1][:3]}　{html.escape(d[2])}</a>（{d[0]} 之後）</li>' for d in DEMOS)
    index = f'<h2 id="演示索引">附：演示索引</h2>\n<ol class="demo-index">\n{items}\n</ol>\n'
    bitems = "\n".join(f'<li><a href="#b{k:02d}">板書 {k:02d}　{html.escape(v[0])}</a>（{v[2].split("–")[1]} 之後）</li>' for k, v in BOARD.items())
    index += f'<h2 id="板書索引">附：板書索引</h2>\n<ol class="demo-index">\n{bitems}\n</ol>\n'
    out = out.replace("</body>", index + "</body>", 1)
    open(OUT, "w", encoding="utf8", newline="\n").write(out)
    return src, out


def check(src, out):
    """逐字稿正文必須與第三版完全相同、順序相同；每支演示恰好插入一次，GIF 都存在。"""
    para = lambda s: re.findall(r'<p><strong>\[(\d\d:\d\d:\d\d)\]</strong> (.*?)</p>', s, re.S)
    assert para(src) == para(out), "逐字稿正文或順序被改動"
    heads = lambda s: re.findall(r"<h2[^>]*>(.*?)</h2>", s, re.S)
    assert heads(out)[:-2] == heads(src), "章節標題被改動"
    figs = re.findall(r'<figure class="demo" id="(r\d\d)">', out)
    assert figs == [d[1][:3] for d in DEMOS], "演示的順序不對"
    srcs = re.findall(r'<img src="([^"]+)"', out)
    assert len(srcs) == 25 + len(BOARD) + 1 and all(os.path.exists(os.path.join(ROOT, p)) for p in srcs)
    boards = re.findall(r'<figure class="demo board" id="b(\d\d)">', out)
    assert [int(b) for b in boards] == sorted(BOARD), "板書的順序不對"
    # 演示的時間順序與正文順序一致
    order = [ts for ts, _ in para(src)]
    pos = [order.index(d[0]) for d in DEMOS]
    assert pos == sorted(pos), "演示沒有依正文順序排列"
    print(f"正文 {len(para(out))} 段與第三版完全相同；{len(figs)} 段演示依正文順序插入；GIF 全部存在；"
          f"轉錄者註 {sum(1 for d in DEMOS if d[4])} 則；板書復現 {len(boards)} 段＋逐步動畫")


if __name__ == "__main__":
    BOARD = load_board()
    s, o = build()
    check(s, o)
    print("已輸出", os.path.relpath(OUT, ROOT))
