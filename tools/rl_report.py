"""強化学習の学習ログ(log.csv)から学習曲線のHTMLレポートを作る。

    python -m tools.rl_report EXP/exp001/runs/selfplay-01 --open

EXP/<実験>/runs/<名前>/ に log.csv と config.json がある想定。実験には依存せず、
`vs_*` 列を勝率チャートに、既知の診断列のうち存在するものを小チャートにする。
外部ライブラリなしで、インラインSVGの1枚のHTMLを書き出す。
"""

from __future__ import annotations

import argparse
import csv
import json
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent

# dataviz スキルの検証済みカテゴリカルパレット(スロット1-4を固定順で使う)
SERIES_COLORS = [
    ("#2a78d6", "#3987e5"),   # blue
    ("#eb6834", "#d95926"),   # orange
    ("#1baf7a", "#199e70"),   # aqua
    ("#eda100", "#c98500"),   # yellow
]

PAD_L, PAD_R, PAD_T, PAD_B = 52, 78, 18, 34

#: CSVに存在するものだけを小チャートにする (id, タイトル, 列名, 表示形式)
SMALL_CHARTS = [
    ("refwin", "探索ありの強さ（reference_win）", "reference_win", "pct"),
    ("entropy", "方策のエントロピー", "entropy", "num"),
    ("kl", "approx KL（1イテレーションの方策変化）", "approx_kl", "num"),
    ("ev", "価値の説明分散（最終結果をどれだけ説明できたか）", "explained_variance", "num"),
    ("vloss", "価値損失（GAEターゲットとの誤差）", "value_loss", "num"),
    ("blackwin", "自己対戦での黒番勝率", "black_win_rate", "pct"),
]


def load_log(run_dir: Path) -> tuple[list[dict], dict]:
    with (run_dir / "log.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    config = {}
    config_path = run_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    return rows, config


def _f(row: dict, key: str) -> float | None:
    value = row.get(key, "")
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _series(rows: list[dict], key: str) -> list[tuple[float, float]]:
    """(iteration, 値) の列。値が空の行(評価していないiter)は飛ばす。"""
    out = []
    for row in rows:
        value = _f(row, key)
        if value is not None:
            out.append((float(row["iteration"]), value))
    return out


def _nice_bounds(values: list[float]) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return lo - 0.5, hi + 0.5
    margin = (hi - lo) * 0.12
    return lo - margin, hi + margin


def _fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def line_chart(
    chart_id: str,
    title: str,
    series: list[tuple[str, list[tuple[float, float]], int]],
    *,
    width: int = 720,
    height: int = 300,
    y_bounds: tuple[float, float] | None = None,
    y_ticks: list[float] | None = None,
    y_format: str = "num",
    reference: tuple[float, str] | None = None,
    markers: bool = False,
    direct_labels: bool = False,
) -> tuple[str, dict]:
    """1つの折れ線チャートのSVGと、ホバー用データを返す。

    series: [(名前, [(x, y), ...], 色スロット), ...]
    """
    xs = [x for _, points, _ in series for x, _ in points]
    ys = [y for _, points, _ in series for _, y in points]
    if not xs:
        return "", {}

    x_lo, x_hi = min(xs), max(xs)
    if x_hi - x_lo < 1e-9:
        x_lo, x_hi = x_lo - 1, x_hi + 1
    y_lo, y_hi = y_bounds or _nice_bounds(ys)

    plot_w = width - PAD_L - PAD_R
    plot_h = height - PAD_T - PAD_B
    sx = lambda x: PAD_L + (x - x_lo) / (x_hi - x_lo) * plot_w              # noqa: E731
    sy = lambda y: PAD_T + (1 - (y - y_lo) / (y_hi - y_lo)) * plot_h        # noqa: E731

    parts = [
        f'<svg id="{chart_id}" class="chart" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{title}" preserveAspectRatio="xMidYMid meet">'
    ]

    # --- グリッドとy軸 ---
    ticks = y_ticks or [y_lo + (y_hi - y_lo) * i / 4 for i in range(5)]
    for tick in ticks:
        y = sy(tick)
        parts.append(f'<line class="grid" x1="{PAD_L}" y1="{y:.1f}" x2="{PAD_L + plot_w}" y2="{y:.1f}"/>')
        label = f"{tick * 100:.0f}%" if y_format == "pct" else _fmt(tick)
        parts.append(f'<text class="tick" x="{PAD_L - 8}" y="{y + 4:.1f}" text-anchor="end">{label}</text>')

    # --- x軸 ---
    steps = 4
    for i in range(steps + 1):
        x_value = x_lo + (x_hi - x_lo) * i / steps
        x = sx(x_value)
        parts.append(
            f'<text class="tick" x="{x:.1f}" y="{PAD_T + plot_h + 20}" text-anchor="middle">{x_value:.0f}</text>'
        )
    parts.append(
        f'<line class="axis" x1="{PAD_L}" y1="{PAD_T + plot_h}" x2="{PAD_L + plot_w}" y2="{PAD_T + plot_h}"/>'
    )

    # --- 参照線(互角ライン等) ---
    if reference is not None:
        value, label = reference
        y = sy(value)
        parts.append(f'<line class="reference" x1="{PAD_L}" y1="{y:.1f}" x2="{PAD_L + plot_w}" y2="{y:.1f}"/>')
        parts.append(f'<text class="reference-label" x="{PAD_L + plot_w + 6}" y="{y + 4:.1f}">{label}</text>')

    # --- データ ---
    for name, points, slot in series:
        if not points:
            continue
        color = f"var(--series-{slot})"
        path = " ".join(
            ("M" if i == 0 else "L") + f"{sx(x):.1f} {sy(y):.1f}" for i, (x, y) in enumerate(points)
        )
        parts.append(f'<path class="line" d="{path}" stroke="{color}"/>')
        if markers:
            for x, y in points:
                parts.append(f'<circle class="marker" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}"/>')
        if direct_labels:
            x, y = points[-1]
            text = f"{y * 100:.0f}%" if y_format == "pct" else _fmt(y)
            parts.append(
                f'<text class="direct-label" x="{sx(x) + 9:.1f}" y="{sy(y) + 4:.1f}" fill="{color}">{name} {text}</text>'
            )

    # --- ホバー(クロスヘア + ツールチップ) ---
    parts.append(f'<line class="crosshair" id="{chart_id}-cross" x1="0" y1="{PAD_T}" x2="0" y2="{PAD_T + plot_h}"/>')
    parts.append(f'<g id="{chart_id}-dots"></g>')
    parts.append(
        f'<rect class="hit" x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" fill="transparent"/>'
    )
    parts.append(f'<text class="chart-title" x="{PAD_L}" y="12">{title}</text>')
    parts.append("</svg>")

    hover = {
        "padL": PAD_L, "padT": PAD_T, "plotW": plot_w, "plotH": plot_h,
        "xLo": x_lo, "xHi": x_hi, "yLo": y_lo, "yHi": y_hi,
        "format": y_format,
        "series": [
            {"name": name, "slot": slot, "points": [[x, y] for x, y in points]}
            for name, points, slot in series
        ],
    }
    return "\n".join(parts), hover


def build_report(run_dir: Path) -> str:
    rows, config = load_log(run_dir)
    if not rows:
        raise SystemExit(f"ログが空です: {run_dir/'log.csv'}")

    benchmarks = [key[3:] for key in rows[0] if key.startswith("vs_")]
    eval_rows = [r for r in rows if _f(r, f"vs_{benchmarks[0]}") is not None] if benchmarks else []

    # --- 勝率(メインチャート) ---
    win_series = [
        (name, _series(rows, f"vs_{name}"), i + 1) for i, name in enumerate(benchmarks[:4])
    ]
    win_svg, win_hover = line_chart(
        "wins",
        "ベンチマークとの勝率（引き分けは0.5勝）",
        win_series,
        width=760,
        height=320,
        y_bounds=(0.0, 1.0),
        y_ticks=[0, 0.25, 0.5, 0.75, 1.0],
        y_format="pct",
        reference=(0.5, "互角"),
        markers=True,
        direct_labels=True,
    )

    # --- 学習の中身(小さいチャートを並べる。y軸が違うので1枚にまとめない) ---
    smalls = [
        (chart_id, title, column, fmt)
        for chart_id, title, column, fmt in SMALL_CHARTS
        if column in rows[0]
    ]
    small_svgs, hovers = [], {"wins": win_hover}
    for chart_id, title, column, fmt in smalls:
        points = _series(rows, column)
        if not points:
            continue
        bounds = (0.0, 1.0) if fmt == "pct" else None
        ticks = [0, 0.25, 0.5, 0.75, 1.0] if fmt == "pct" else None
        svg, hover = line_chart(
            chart_id, title, [(title, points, 1)],
            width=380, height=190, y_bounds=bounds, y_ticks=ticks, y_format=fmt,
            reference=(0.5, "") if fmt == "pct" else None,
        )
        small_svgs.append(f'<div class="card small">{svg}</div>')
        hovers[chart_id] = hover

    # --- ヘッドライン ---
    latest = eval_rows[-1] if eval_rows else {}
    tiles = "".join(
        f'<div class="tile"><div class="tile-label">'
        f'<span class="swatch" style="background:var(--series-{i + 1})"></span>vs {name}</div>'
        f'<div class="tile-value">{(_f(latest, f"vs_{name}") or 0) * 100:.0f}<span>%</span></div></div>'
        for i, name in enumerate(benchmarks[:4])
    )

    # --- テーブル(コントラスト対策の代替表現も兼ねる) ---
    header = "".join(f"<th>vs {name}</th>" for name in benchmarks)
    body = "".join(
        "<tr><td>{}</td><td>{}</td>{}<td>{}</td><td>{}</td></tr>".format(
            row["iteration"],
            row["total_games"],
            "".join(f'<td>{(_f(row, f"vs_{n}") or 0) * 100:.0f}%</td>' for n in benchmarks),
            _fmt(_f(row, "entropy") or 0),
            _fmt(_f(row, "value_loss") or 0),
        )
        for row in eval_rows
    )

    meta = []
    if config:
        meta = [
            f"{config.get('games_per_iter')}局/iter",
            f"{config.get('iters')}iter",
            f"lr {config.get('lr')}",
            f"{config.get('channels')}ch×{config.get('blocks') + 1}層",
            f"entropy {config.get('entropy_coef')}",
            f"seed {config.get('seed')}",
        ]
    last = rows[-1]
    meta += [f"総対局 {last['total_games']}局", f"{float(last['elapsed_sec']) / 60:.1f}分"]

    return _TEMPLATE.replace("__RUN__", f"{run_dir.parent.parent.name} — {run_dir.name}") \
        .replace("__META__", " · ".join(str(m) for m in meta)) \
        .replace("__TILES__", tiles) \
        .replace("__WINS__", win_svg) \
        .replace("__SMALLS__", "\n".join(small_svgs)) \
        .replace("__THEAD__", header) \
        .replace("__TBODY__", body) \
        .replace("__HOVER__", json.dumps(hovers))


_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>学習レポート __RUN__</title>
<style>
  .viz-root {
    color-scheme: light;
    --surface-1: #fcfcfb; --surface-2: #ffffff;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #78776f;
    --line-soft: #e4e3de;
    --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a; --series-4: #eda100;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root {
      color-scheme: dark;
      --surface-1: #1a1a19; --surface-2: #232322;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --text-muted: #97968c;
      --line-soft: #35352f;
      --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
    }
  }
  :root[data-theme="dark"] .viz-root {
    color-scheme: dark;
    --surface-1: #1a1a19; --surface-2: #232322;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --text-muted: #97968c;
    --line-soft: #35352f;
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --series-4: #c98500;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--surface-1); }
  .viz-root {
    background: var(--surface-1); color: var(--text-primary); min-height: 100vh; padding: 28px 24px 48px;
    font-family: system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif;
  }
  .wrap { max-width: 860px; margin: 0 auto; }
  h1 { font-size: 19px; margin: 0 0 4px; font-weight: 600; }
  .meta { color: var(--text-secondary); font-size: 13px; margin-bottom: 20px; }
  .card { background: var(--surface-2); border: 1px solid var(--line-soft); border-radius: 10px; padding: 14px 12px; }
  .tiles { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
  .tile { flex: 1 1 150px; background: var(--surface-2); border: 1px solid var(--line-soft); border-radius: 10px; padding: 12px 14px; }
  .tile-label { font-size: 12px; color: var(--text-secondary); display: flex; align-items: center; gap: 6px; }
  .tile-value { font-size: 30px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 4px; }
  .tile-value span { font-size: 15px; color: var(--text-secondary); margin-left: 2px; }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--text-secondary); margin: 2px 0 0 52px; }
  .legend span { display: flex; align-items: center; gap: 6px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; margin-top: 12px; }
  .chart { width: 100%; height: auto; display: block; overflow: visible; }
  .grid { stroke: var(--line-soft); stroke-width: 1; }
  .axis { stroke: var(--line-soft); stroke-width: 1; }
  .tick { fill: var(--text-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .chart-title { fill: var(--text-secondary); font-size: 12px; }
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .marker { stroke: var(--surface-2); stroke-width: 2; }
  .direct-label { font-size: 11px; font-weight: 600; }
  .reference { stroke: var(--text-muted); stroke-width: 1; stroke-dasharray: 4 4; opacity: .6; }
  .reference-label { fill: var(--text-muted); font-size: 11px; }
  .crosshair { stroke: var(--text-muted); stroke-width: 1; opacity: 0; }
  .crosshair.on { opacity: .5; }
  .tooltip {
    position: fixed; pointer-events: none; display: none; z-index: 10;
    background: var(--surface-2); border: 1px solid var(--line-soft); border-radius: 8px;
    padding: 7px 10px; font-size: 12px; color: var(--text-primary);
    box-shadow: 0 4px 14px rgba(0,0,0,.18); white-space: nowrap;
  }
  .tooltip b { font-weight: 600; }
  .tooltip .row { display: flex; align-items: center; gap: 6px; margin-top: 3px; }
  .tooltip .val { margin-left: auto; font-variant-numeric: tabular-nums; }
  details { margin-top: 18px; }
  summary { cursor: pointer; font-size: 13px; color: var(--text-secondary); }
  table { border-collapse: collapse; margin-top: 10px; font-size: 12px; font-variant-numeric: tabular-nums; width: 100%; }
  th, td { border-bottom: 1px solid var(--line-soft); padding: 5px 8px; text-align: right; }
  th { color: var(--text-secondary); font-weight: 500; }
  th:first-child, td:first-child { text-align: left; }
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap">
  <h1>__RUN__</h1>
  <div class="meta">__META__</div>

  <div class="tiles">__TILES__</div>

  <div class="card">
    __WINS__
    <div class="legend" id="legend"></div>
  </div>

  <div class="grid-2">__SMALLS__</div>

  <details>
    <summary>数値で見る（評価したイテレーションのみ）</summary>
    <table>
      <thead><tr><th>iter</th><th>総対局</th>__THEAD__<th>entropy</th><th>value loss</th></tr></thead>
      <tbody>__TBODY__</tbody>
    </table>
  </details>
</div>
</div>
<div class="tooltip" id="tooltip"></div>

<script>
const HOVER = __HOVER__;
const tooltip = document.getElementById('tooltip');

// 凡例(2系列以上なので必須)
const wins = HOVER.wins;
if (wins) {
  document.getElementById('legend').innerHTML = wins.series
    .map(s => `<span><i class="swatch" style="background:var(--series-${s.slot})"></i>${s.name}</span>`)
    .join('');
}

const fmt = (v, f) => f === 'pct' ? (v * 100).toFixed(0) + '%' : (Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));

for (const [id, spec] of Object.entries(HOVER)) {
  const svg = document.getElementById(id);
  if (!svg) continue;
  const hit = svg.querySelector('.hit');
  const cross = document.getElementById(id + '-cross');
  const dots = document.getElementById(id + '-dots');
  const toX = (x) => spec.padL + (x - spec.xLo) / (spec.xHi - spec.xLo) * spec.plotW;
  const toY = (y) => spec.padT + (1 - (y - spec.yLo) / (spec.yHi - spec.yLo)) * spec.plotH;

  hit.addEventListener('pointermove', (e) => {
    const rect = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    const xUser = (e.clientX - rect.left) / rect.width * vb.width;
    const xValue = spec.xLo + (xUser - spec.padL) / spec.plotW * (spec.xHi - spec.xLo);

    let rows = '', anchor = null;
    let marks = '';
    for (const s of spec.series) {
      if (!s.points.length) continue;
      let best = s.points[0];
      for (const p of s.points) if (Math.abs(p[0] - xValue) < Math.abs(best[0] - xValue)) best = p;
      anchor = anchor ?? best;
      rows += `<div class="row"><i class="swatch" style="background:var(--series-${s.slot})"></i>`
           +  `${s.name}<b class="val">${fmt(best[1], spec.format)}</b></div>`;
      marks += `<circle cx="${toX(best[0]).toFixed(1)}" cy="${toY(best[1]).toFixed(1)}" r="4.5" `
            +  `fill="var(--series-${s.slot})" stroke="var(--surface-2)" stroke-width="2"/>`;
    }
    if (!anchor) return;
    cross.setAttribute('x1', toX(anchor[0])); cross.setAttribute('x2', toX(anchor[0]));
    cross.classList.add('on');
    dots.innerHTML = marks;
    tooltip.innerHTML = `<b>iteration ${anchor[0]}</b>${rows}`;
    tooltip.style.display = 'block';
    tooltip.style.left = Math.min(e.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8) + 'px';
    tooltip.style.top = (e.clientY + 14) + 'px';
  });
  hit.addEventListener('pointerleave', () => {
    cross.classList.remove('on');
    dots.innerHTML = '';
    tooltip.style.display = 'none';
  });
}
</script>
</body>
</html>
"""


def print_summary(run_dir: Path) -> None:
    rows, _ = load_log(run_dir)
    benchmarks = [key[3:] for key in rows[0] if key.startswith("vs_")]
    evals = [r for r in rows if _f(r, f"vs_{benchmarks[0]}") is not None]
    print(f"{'iter':>6} {'対局':>8} " + " ".join(f"{'vs ' + n:>13}" for n in benchmarks) + f" {'entropy':>8}")
    for row in evals:
        cells = " ".join(f"{(_f(row, f'vs_{n}') or 0):>12.0%} " for n in benchmarks)
        print(f"{row['iteration']:>6} {row['total_games']:>8} {cells}{_f(row, 'entropy') or 0:>8.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="学習ログからHTMLレポートを作る")
    parser.add_argument("run", type=Path, help="runs/<name> ディレクトリ")
    parser.add_argument("--out", type=Path, default=None, help="出力先(既定は <run>/report.html)")
    parser.add_argument("--open", action="store_true", help="書き出したHTMLをブラウザで開く")
    args = parser.parse_args(argv)

    run_dir = args.run if args.run.is_absolute() else Path.cwd() / args.run
    if not run_dir.exists():
        run_dir = HERE / args.run
    out = args.out or run_dir / "report.html"
    out.write_text(build_report(run_dir), encoding="utf-8")

    print_summary(run_dir)
    print(f"\nレポート: {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
