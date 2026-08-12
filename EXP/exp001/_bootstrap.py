"""リポジトリルートを import パスに追加する(tools を使うため)。

exp001 のモジュールは、tools を import する前にこれを import する。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
