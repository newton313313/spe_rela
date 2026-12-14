"""狹義相對論演示共用的小工具（單位取 c = 1，速度以 c 為單位）。

給 04_演示 裡的 rNN_*.py 用：
    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sr import gamma, lorentz, inverse_lorentz, galilean, interval, MATHPOT_TOOLS
    sys.path.insert(0, MATHPOT_TOOLS); from demo_common import plt, save_gif, title, ok
"""
import os

import numpy as np

# 分享版：demo_common.py 就放在本資料夾，所以「mathpot 工具資料夾」就是這裡
MATHPOT_TOOLS = os.path.dirname(os.path.abspath(__file__))


def gamma(v):
    """γ = 1/√(1 − v²)。講者口中「小於 1 的縮減率」是 1/γ。"""
    v = np.asarray(v, float)
    assert np.all(np.abs(v) < 1), "速度必須小於光速"
    return 1.0 / np.sqrt(1.0 - v * v)


def lorentz(t, x, v):
    """把事件 (t, x) 從靜止系換到以速度 v 沿 +x 運動的系：(t', x')。"""
    g = gamma(v)
    return g * (t - v * x), g * (x - v * t)


def inverse_lorentz(tp, xp, v):
    """lorentz 的反轉換：由運動系的 (t', x') 回到靜止系。"""
    return lorentz(tp, xp, -v)


def galilean(t, x, v):
    """伽利略轉換：t' = t，x' = x − v t。"""
    return np.asarray(t, float) + 0 * np.asarray(x, float), np.asarray(x, float) - v * np.asarray(t, float)


def interval(t, x, y=0.0, z=0.0):
    """時空間隔 s² = t² − x² − y² − z²（c = 1），所有慣性系都相同。"""
    return np.asarray(t) ** 2 - np.asarray(x) ** 2 - np.asarray(y) ** 2 - np.asarray(z) ** 2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t, x, v = rng.normal(size=200), rng.normal(size=200), rng.uniform(-0.95, 0.95, 200)
    tp, xp = lorentz(t, x, v)
    assert np.allclose(interval(tp, xp), interval(t, x)), "間隔應不變"
    assert np.allclose(inverse_lorentz(tp, xp, v), (t, x)), "反轉換應回到原事件"
    assert np.isclose(gamma(0.6), 1.25)
    print("sr.py 自我檢查通過")
