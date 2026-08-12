"""学習済みエージェントを名前で引けるようにするレジストリ。

`tools/othello` は実験に依存しないが、このモジュールだけは例外で
`EXP/expXXX/` のチェックポイントを読みに行く。実験ごとにネットワークの定義が
違うので、実験ディレクトリのモジュールを名前空間を隔離して import する。

    from tools.agent_zoo import ZOO, build_agent

    agent = build_agent("exp008-mcts64")

チェックポイントが無い実験は自動的に一覧から外れる（学習前でも動く）。
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]

#: 実験モジュールが使う名前（import のたびに掃除する）
_EXP_MODULES = (
    "net", "evaluate", "features", "selfplay", "mcts",
    "learn", "replay", "symmetry", "ppo", "train", "_bootstrap",
)


def _load_experiment(exp: str, names: tuple[str, ...] = ("net", "evaluate")) -> dict:
    """EXP/<exp>/ のモジュールを隔離して読み込む。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for name in _EXP_MODULES:
        sys.modules.pop(name, None)
    path = str(ROOT / "EXP" / exp)
    sys.path.insert(0, path)
    try:
        return {name: importlib.import_module(name) for name in names}
    finally:
        sys.path.remove(path)


@dataclass
class ZooEntry:
    """一覧に出すエージェント1体ぶんの情報。"""

    name: str
    label: str
    kind: str                      # "heuristic" | "rl"
    build: Callable[[int], object] = field(repr=False)
    description: str = ""
    elo: float | None = None
    checkpoint: Path | None = None

    @property
    def available(self) -> bool:
        return self.checkpoint is None or self.checkpoint.exists()


# --------------------------------------------------------------------------
# ヒューリスティック
# --------------------------------------------------------------------------

_HEURISTICS = [
    ("random", "ランダム", "合法手から一様ランダムに選ぶ"),
    ("greedy", "貪欲", "最も多く裏返せる手を選ぶ"),
    ("positional", "位置評価", "隅を重視した1手読み"),
    ("minimax2", "ミニマックス2手", "2手先読み"),
    ("minimax4", "ミニマックス4手", "4手先読み"),
    ("ab4", "アルファベータ4手", "4手先読み + 終盤完全読み"),
    ("ab6", "アルファベータ6手", "6手先読み + 終盤完全読み"),
    ("ab8", "アルファベータ8手", "8手先読み + 終盤完全読み（重い）"),
]


def _heuristic_builder(name: str) -> Callable[[int], object]:
    def build(seed: int = 0):
        from tools.othello import make_agent

        return make_agent(name, seed=seed)

    return build


# --------------------------------------------------------------------------
# 学習済みエージェント
# --------------------------------------------------------------------------

_nets: dict[str, object] = {}


def _ppo_net(exp: str, run: str):
    """exp001〜004（PPO期）のネットワークを読む。"""
    key = f"{exp}/{run}"
    if key not in _nets:
        import torch

        mods = _load_experiment("exp002")     # exp001〜003 はネット定義が同じ
        path = ROOT / "EXP" / exp / "runs" / run / "checkpoints" / "latest.pt"
        ck = torch.load(path, weights_only=False)
        cfg = ck["config"]
        net = mods["net"].PolicyValueNet(
            size=cfg["size"], channels=cfg["channels"], blocks=cfg["blocks"]
        )
        net.load_state_dict(ck["model"])
        net.eval()
        _nets[key] = (net, mods)
    return _nets[key]


def _az_net(exp: str, run: str):
    """exp005〜008（AlphaZero期）のネットワークを読む。"""
    key = f"{exp}/{run}"
    if key not in _nets:
        import torch

        mods = _load_experiment(exp)
        path = ROOT / "EXP" / exp / "runs" / run / "checkpoints" / "latest.pt"
        ck = torch.load(path, weights_only=False)
        cfg = ck["config"]
        kwargs = dict(size=cfg["size"], channels=cfg["channels"], blocks=cfg["blocks"])
        if "policy_channels" in cfg:          # exp008 以降の残差ネット
            kwargs.update(
                policy_channels=cfg["policy_channels"],
                value_channels=cfg["value_channels"],
                value_hidden=cfg["value_hidden"],
                batch_norm=not cfg.get("no_batch_norm", False),
            )
        net = mods["net"].PolicyValueNet(**kwargs)
        net.load_state_dict(ck["model"])
        net.eval()
        _nets[key] = (net, mods)
    return _nets[key]


def _ppo_builder(exp: str, run: str) -> Callable[[int], object]:
    def build(seed: int = 0):
        net, mods = _ppo_net(exp, run)
        return mods["evaluate"].NetAgent(net, seed=seed)

    return build


def _az_builder(exp: str, run: str, simulations: int) -> Callable[[int], object]:
    def build(seed: int = 0):
        net, mods = _az_net(exp, run)
        if simulations <= 0:
            return mods["evaluate"].PolicyAgent(net, seed=seed)
        return mods["evaluate"].MCTSAgent(net, simulations=simulations, seed=seed)

    return build


_RL = [
    ("exp001-ppo", "PPO 自己対戦", "exp001", "selfplay-01", None, "最初のPPO。方策のみ"),
    ("exp002-ppo", "PPO +プール", "exp002", "pool-01", None, "過去の自分とも対戦させたPPO"),
    ("exp005-mcts32", "AlphaZero 小 (32読み)", "exp005", "az-01", 32, "3.2万パラメータ + MCTS32"),
    ("exp008-policy", "AlphaZero 大 (読みなし)", "exp008", "resnet-L", 0, "90万パラメータ。探索せず直感のみ"),
    ("exp008-mcts8", "AlphaZero 大 (8読み)", "exp008", "resnet-L", 8, "90万パラメータ + MCTS8"),
    ("exp008-mcts32", "AlphaZero 大 (32読み)", "exp008", "resnet-L", 32, "90万パラメータ + MCTS32"),
    ("exp008-mcts64", "AlphaZero 大 (64読み)", "exp008", "resnet-L", 64, "90万パラメータ + MCTS64"),
    ("exp008-mcts128", "AlphaZero 大 (128読み)", "exp008", "resnet-L", 128, "最強。90万パラメータ + MCTS128"),
]


def _build_zoo() -> dict[str, ZooEntry]:
    zoo: dict[str, ZooEntry] = {}
    for name, label, description in _HEURISTICS:
        zoo[name] = ZooEntry(
            name=name, label=label, kind="heuristic",
            build=_heuristic_builder(name), description=description,
        )
    for name, label, exp, run, sims, description in _RL:
        checkpoint = ROOT / "EXP" / exp / "runs" / run / "checkpoints" / "latest.pt"
        builder = _ppo_builder(exp, run) if sims is None else _az_builder(exp, run, sims)
        zoo[name] = ZooEntry(
            name=name, label=label, kind="rl", build=builder,
            description=description, checkpoint=checkpoint,
        )
    return zoo


ZOO: dict[str, ZooEntry] = _build_zoo()


def available_entries() -> list[ZooEntry]:
    """チェックポイントが存在するものだけ返す。"""
    return [entry for entry in ZOO.values() if entry.available]


def build_agent(name: str, seed: int = 0):
    if name not in ZOO:
        raise KeyError(f"未知のエージェント: {name} (利用可能: {', '.join(ZOO)})")
    return ZOO[name].build(seed)


def set_ratings(ratings: dict[str, float]) -> None:
    """測定した Elo を流し込む。"""
    for name, value in ratings.items():
        if name in ZOO:
            ZOO[name].elo = float(value)


def load_ratings(path: str | Path | None = None) -> dict[str, float]:
    """`tools/ratings.json` があれば読む。"""
    import json

    path = Path(path) if path else ROOT / "tools" / "ratings.json"
    if not path.exists():
        return {}
    ratings = json.loads(path.read_text(encoding="utf-8"))
    set_ratings(ratings)
    return ratings


def ladder(count: int = 5, names: list[str] | None = None) -> list[ZooEntry]:
    """Eloが等間隔になるように count 体を選ぶ（最弱と最強は必ず含む）。"""
    entries = [
        e for e in (available_entries() if names is None else [ZOO[n] for n in names])
        if e.elo is not None
    ]
    if len(entries) <= count:
        return sorted(entries, key=lambda e: e.elo)
    entries.sort(key=lambda e: e.elo)
    low, high = entries[0].elo, entries[-1].elo
    targets = [low + (high - low) * i / (count - 1) for i in range(count)]

    chosen: list[ZooEntry] = []
    for target in targets:
        best = min(
            (e for e in entries if e not in chosen), key=lambda e: abs(e.elo - target)
        )
        chosen.append(best)
    return sorted(chosen, key=lambda e: e.elo)
