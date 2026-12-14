"""依序執行 04_演示 裡的全部 rNN_*.py，回報哪些通過。

用法（在 04_演示 資料夾）：
    python run_all.py          全部
    python run_all.py r1       只跑檔名以 r1 開頭的（r10–r19）
"""
import glob
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
prefix = sys.argv[1] if len(sys.argv) > 1 else "r"
env = dict(os.environ, PYTHONUTF8="1")
failed = []
for path in sorted(glob.glob(os.path.join(here, "r[0-9][0-9]_*.py"))):
    name = os.path.basename(path)
    if not name.startswith(prefix):
        continue
    t0 = time.time()
    result = subprocess.run([sys.executable, path], cwd=here, env=env)
    print(f"--- {name}：{'通過' if result.returncode == 0 else '失敗'}（{time.time() - t0:.0f} 秒）\n")
    if result.returncode != 0:
        failed.append(name)

print("全部通過" if not failed else "失敗：" + "、".join(failed))
sys.exit(1 if failed else 0)
