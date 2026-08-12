"""レポート生成は tools/rl_report.py に移した。互換のために残しているシム。

    python EXP/exp001/report.py runs/selfplay-01 --open
    python -m tools.rl_report EXP/exp001/runs/selfplay-01 --open   # こちらが本体
"""

import sys

import _bootstrap  # noqa: F401
from tools.rl_report import main

if __name__ == "__main__":
    raise SystemExit(main())
