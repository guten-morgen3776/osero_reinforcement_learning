"""棋譜をブラウザで再生するHTMLビューアを生成する。

外部ライブラリもネット接続も不要な1枚のHTMLを書き出す。局面はPython側で
計算して埋め込むので、JS側でオセロのルールを再実装していない。
UIは動画プレイヤー相当(再生/一時停止 + シークバー)。
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Sequence

from .board import BLACK, PASS, WHITE, Board
from .game import GameRecord, square_name


def _frames(record: GameRecord) -> list[dict]:
    """各手番の局面をシリアライズしやすい形にする。"""
    frames = []
    boards = record.boards()
    moves: list[int | None] = [None, *record.moves]
    for ply, (board, move) in enumerate(zip(boards, moves)):
        cells = []
        legal = []
        for sq in range(board.n_squares):
            bit = 1 << sq
            cells.append("b" if board.black & bit else "w" if board.white & bit else ".")
            legal.append("*" if board.legal_mask & bit else ".")
        black_count, white_count = board.counts
        frames.append(
            {
                "cells": "".join(cells),
                "legal": "".join(legal),
                "player": board.player,
                "black": black_count,
                "white": white_count,
                "move": move,
                "label": (
                    "開始局面"
                    if move is None
                    else f"{ply}. " + ("パス" if move == PASS else square_name(move, board.size))
                ),
                "flips": _flipped_squares(boards[ply - 1], move) if ply > 0 else [],
            }
        )
    return frames


def _flipped_squares(previous: Board, move: int | None) -> list[int]:
    if move is None or move == PASS:
        return []
    return previous.flips(move)


def _game_payload(record: GameRecord, index: int) -> dict:
    outcome = {BLACK: "黒の勝ち", WHITE: "白の勝ち"}.get(record.result, "引き分け")
    return {
        "index": index,
        "size": record.size,
        "blackName": record.black_name,
        "whiteName": record.white_name,
        "blackDiscs": record.black_discs,
        "whiteDiscs": record.white_discs,
        "result": record.result,
        "outcome": outcome,
        "summary": record.summary(),
        "notation": record.notation(),
        "meta": record.meta,
        "frames": _frames(record),
    }


def build_html(
    records: Sequence[GameRecord] | GameRecord,
    *,
    title: str = "オセロ 棋譜ビューア",
    autoplay: bool = False,
    speed_ms: int = 500,
) -> str:
    """棋譜(1局または複数局)から自己完結HTMLの文字列を作る。

    autoplay=True なら開いた時点で再生を始める(既定は停止状態で開く)。
    speed_ms は再生時の1手あたりのミリ秒。
    """
    if isinstance(records, GameRecord):
        records = [records]
    if not records:
        raise ValueError("棋譜が空です")

    payload = {
        "title": title,
        "autoplay": autoplay,
        "speedMs": speed_ms,
        "games": [_game_payload(r, i) for i, r in enumerate(records)],
    }
    data = json.dumps(payload, ensure_ascii=False)
    return _TEMPLATE.replace("__TITLE__", title).replace("__DATA__", data)


def write_html(
    records: Sequence[GameRecord] | GameRecord,
    path: str | Path = "games.html",
    *,
    title: str = "オセロ 棋譜ビューア",
    autoplay: bool = False,
    speed_ms: int = 500,
    open_browser: bool = False,
) -> Path:
    """棋譜をHTMLに書き出してパスを返す。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        build_html(records, title=title, autoplay=autoplay, speed_ms=speed_ms),
        encoding="utf-8",
    )
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path


_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #f4f5f7; --panel: #ffffff; --text: #1c1f23; --muted: #6b7280;
    --line: #d9dce1; --felt: #1f7a4d; --felt-line: #17603c; --accent: #2f6feb;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #14171c; --panel: #1c2027; --text: #e8eaed; --muted: #9aa2ad;
      --line: #2e343d; --felt: #1a6b44; --felt-line: #124d31; --accent: #6a9bff;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif;
  }
  h1 { font-size: 18px; margin: 0 0 16px; font-weight: 600; }
  .wrap { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; max-width: 1000px; margin: 0 auto; }
  .col-board { flex: 1 1 420px; min-width: 320px; }
  .col-side { flex: 0 1 300px; min-width: 260px; display: flex; flex-direction: column; gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px; }

  .board-outer { background: var(--felt); border-radius: 10px; padding: 26px 8px 8px 26px; position: relative; }
  .board { display: grid; gap: 1px; background: var(--felt-line); border: 1px solid var(--felt-line); aspect-ratio: 1 / 1; }
  .cell { background: var(--felt); position: relative; display: flex; align-items: center; justify-content: center; }
  .disc { width: 78%; height: 78%; border-radius: 50%; }
  .disc.b { background: radial-gradient(circle at 32% 28%, #55595f, #101216 70%); }
  .disc.w { background: radial-gradient(circle at 32% 28%, #ffffff, #c9ccd1 72%); }
  .disc.flipped { animation: pop .3s ease; }
  @keyframes pop { from { transform: scale(.5); } to { transform: scale(1); } }
  .legal { width: 22%; height: 22%; border-radius: 50%; background: rgba(255,255,255,.45); }
  .cell.last::after {
    content: ""; position: absolute; inset: 6%; border: 2px solid #ffd54a; border-radius: 4px;
  }
  .coord { position: absolute; color: rgba(255,255,255,.75); font-size: 11px; font-variant-numeric: tabular-nums; }

  /* --- 動画プレイヤー風のトランスポート --- */
  .transport {
    display: flex; align-items: center; gap: 12px; margin-top: 14px;
    user-select: none; -webkit-user-select: none;
  }
  .play-btn {
    flex: 0 0 auto; width: 42px; height: 42px; border-radius: 50%; border: none;
    background: var(--accent); color: #fff; font-size: 15px; line-height: 1; cursor: pointer;
    display: flex; align-items: center; justify-content: center; padding: 0;
  }
  .play-btn:hover { filter: brightness(1.1); }
  .ghost-btn {
    flex: 0 0 auto; width: 32px; height: 32px; border-radius: 50%; padding: 0;
    background: transparent; border: 1px solid var(--line); color: var(--muted);
    font-size: 12px; cursor: pointer; display: flex; align-items: center; justify-content: center;
  }
  .ghost-btn:hover { color: var(--text); border-color: var(--accent); }
  .seek {
    position: relative; flex: 1 1 auto; height: 32px; display: flex; align-items: center;
    cursor: grab; touch-action: none;
  }
  .seek.dragging { cursor: grabbing; }
  .seek-track { position: relative; width: 100%; height: 8px; margin: 0 10px; border-radius: 4px; background: var(--line); }
  .seek-fill { position: absolute; top: 0; left: 0; bottom: 0; width: 0; border-radius: 4px; background: var(--accent); }
  .seek-marks { position: absolute; top: 0; left: 0; right: 0; bottom: 0; }
  .seek-mark { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: rgba(255,214,74,.95); }
  .seek-knob {
    position: absolute; top: 50%; left: 0; width: 20px; height: 20px; margin: -10px 0 0 -10px;
    border-radius: 50%; background: var(--accent); border: 2px solid var(--panel);
    box-shadow: 0 1px 5px rgba(0,0,0,.4); transition: transform .12s ease;
  }
  .seek:hover .seek-knob { transform: scale(1.15); }
  .seek.dragging .seek-knob { transform: scale(1.3); }
  .seek-tip {
    position: absolute; bottom: 28px; transform: translateX(-50%); display: none; pointer-events: none;
    background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
    padding: 3px 8px; font-size: 12px; white-space: nowrap; box-shadow: 0 2px 8px rgba(0,0,0,.18);
  }
  .time { flex: 0 0 auto; font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; min-width: 62px; text-align: right; }
  select {
    background: var(--panel); color: var(--text); border: 1px solid var(--line);
    border-radius: 6px; padding: 5px 8px; font-size: 13px; cursor: pointer;
  }
  .hint { margin-top: 10px; font-size: 12px; color: var(--muted); }

  .scorebar { display: flex; height: 22px; border-radius: 5px; overflow: hidden; border: 1px solid var(--line); margin-top: 10px; }
  .scorebar div { display: flex; align-items: center; font-size: 12px; font-variant-numeric: tabular-nums; transition: width .12s linear; }
  .scorebar .sb-b { background: #23262b; color: #fff; justify-content: flex-start; padding-left: 6px; }
  .scorebar .sb-w { background: #e6e8ea; color: #23262b; justify-content: flex-end; padding-right: 6px; }

  .row { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; }
  .muted { color: var(--muted); }
  .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; margin-bottom: 6px; }
  .turn-dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%; vertical-align: -1px; margin-right: 5px; border: 1px solid var(--line); }
  .moves { max-height: 240px; overflow-y: auto; display: flex; flex-wrap: wrap; gap: 4px; }
  .moves button {
    padding: 3px 7px; font-size: 12px; font-variant-numeric: tabular-nums; cursor: pointer;
    background: var(--panel); color: var(--text); border: 1px solid var(--line); border-radius: 6px;
  }
  .moves button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  #gameSelect { width: 100%; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<div class="wrap">
  <div class="col-board">
    <div class="board-outer" id="boardOuter"><div class="board" id="board"></div></div>
    <div class="scorebar"><div class="sb-b" id="sbB"></div><div class="sb-w" id="sbW"></div></div>

    <div class="transport">
      <button class="ghost-btn" id="restart" title="最初から (Home)">&#9198;</button>
      <button class="play-btn" id="play" title="再生 / 一時停止 (Space)">&#9654;</button>
      <div class="seek" id="seek">
        <div class="seek-track" id="seekTrack">
          <div class="seek-fill" id="seekFill"></div>
          <div class="seek-marks" id="seekMarks"></div>
          <div class="seek-knob" id="seekKnob"></div>
        </div>
        <div class="seek-tip" id="seekTip"></div>
      </div>
      <div class="time" id="timeText"></div>
      <select id="speed" title="再生速度">
        <option value="2000">0.25x</option>
        <option value="1000">0.5x</option>
        <option value="500">1x</option>
        <option value="250">2x</option>
        <option value="100">5x</option>
        <option value="40">12x</option>
      </select>
    </div>
    <div class="hint">
      つまみをドラッグすると盤がその局面まで進みます / Space で自動再生・一時停止 /
      &larr; &rarr; で1手ずつ / &uarr; &darr; で対局切替
    </div>
  </div>

  <div class="col-side">
    <div class="card" id="gameCard">
      <div class="label">対局</div>
      <select id="gameSelect"></select>
      <div class="row" style="margin-top:10px"><span id="players"></span></div>
      <div class="row muted" id="outcome" style="margin-top:4px"></div>
    </div>
    <div class="card">
      <div class="label">現在の局面</div>
      <div class="row"><span id="plyText"></span><span id="turnText"></span></div>
      <div class="row muted" style="margin-top:4px"><span id="lastMove"></span></div>
    </div>
    <div class="card">
      <div class="label">棋譜</div>
      <div class="moves" id="moveList"></div>
    </div>
  </div>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const el = (id) => document.getElementById(id);

let gameIndex = 0;
let ply = 0;          // 表示中の局面(整数)
let position = 0;     // 再生位置(連続値)。シークバーはこちらを見る
let playing = false;
let raf = null, lastTs = null;
let dragging = false, resumeAfterDrag = false;

const game = () => DATA.games[gameIndex];
const frames = () => game().frames;
const lastPly = () => frames().length - 1;
const frame = () => frames()[ply];
const msPerMove = () => parseInt(el('speed').value, 10);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// --- 組み立て -------------------------------------------------------------

function buildBoard() {
  const size = game().size;
  const board = el('board');
  board.style.gridTemplateColumns = `repeat(${size}, 1fr)`;
  board.innerHTML = '';
  for (let i = 0; i < size * size; i++) {
    const cell = document.createElement('div');
    cell.className = 'cell';
    cell.innerHTML = '<div class="mark"></div>';
    board.appendChild(cell);
  }
  const outer = el('boardOuter');
  outer.querySelectorAll('.coord').forEach(n => n.remove());
  for (let i = 0; i < size; i++) {
    const top = document.createElement('div');
    top.className = 'coord';
    top.textContent = String.fromCharCode(97 + i);
    top.style.left = `calc(26px + (100% - 34px) * ${(i + 0.5) / size})`;
    top.style.top = '8px';
    top.style.transform = 'translateX(-50%)';
    outer.appendChild(top);
    const left = document.createElement('div');
    left.className = 'coord';
    left.textContent = i + 1;
    left.style.top = `calc(26px + (100% - 34px) * ${(i + 0.5) / size})`;
    left.style.left = '9px';
    left.style.transform = 'translateY(-50%)';
    outer.appendChild(left);
  }
}

function buildMoveList() {
  const list = el('moveList');
  list.innerHTML = '';
  frames().forEach((f, i) => {
    const b = document.createElement('button');
    b.textContent = i === 0 ? '開始' : f.label;
    b.onclick = () => { pause(); seekTo(i); };
    list.appendChild(b);
  });
}

function buildSeekMarks() {
  // パスの位置をシークバー上に印として出す
  const marks = el('seekMarks');
  marks.innerHTML = '';
  frames().forEach((f, i) => {
    if (f.move !== -1) return;
    const mark = document.createElement('div');
    mark.className = 'seek-mark';
    mark.title = `${i}手目: パス`;
    mark.style.left = (100 * i / lastPly()) + '%';
    marks.appendChild(mark);
  });
}

function buildGameSelect() {
  const select = el('gameSelect');
  select.innerHTML = '';
  DATA.games.forEach((g, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `#${i + 1}  ${g.blackName}(黒) ${g.blackDiscs}-${g.whiteDiscs} ${g.whiteName}(白)  ${g.outcome}`;
    select.appendChild(opt);
  });
  select.value = gameIndex;
  select.onchange = () => selectGame(parseInt(select.value, 10));
  el('gameCard').style.display = DATA.games.length > 1 ? '' : 'none';
}

function selectGame(index, autoplay) {
  // 明示指定が無ければ、いまの再生状態を引き継ぐ(勝手に再生し始めない)
  const resume = autoplay === undefined ? playing : autoplay;
  pause();
  gameIndex = index;
  ply = 0;
  position = 0;
  el('gameSelect').value = index;
  buildBoard();
  buildMoveList();
  buildSeekMarks();
  render();
  if (resume) play();
}

// --- 描画 -----------------------------------------------------------------

function renderBoard() {
  const g = game(), f = frame(), size = g.size;
  const cells = el('board').children;
  const flips = new Set(dragging ? [] : (f.flips || []));
  for (let i = 0; i < size * size; i++) {
    const cell = cells[i];
    const mark = cell.firstChild;
    const c = f.cells[i];
    cell.classList.toggle('last', f.move != null && f.move >= 0 && i === f.move);
    if (c === '.') {
      mark.className = f.legal[i] === '*' ? 'legal' : 'mark';
    } else {
      mark.className = 'disc ' + c + (flips.has(i) ? ' flipped' : '');
    }
  }

  const total = f.black + f.white;
  el('sbB').style.width = (100 * f.black / total) + '%';
  el('sbW').style.width = (100 * f.white / total) + '%';
  el('sbB').textContent = f.black;
  el('sbW').textContent = f.white;
}

function renderInfo() {
  const g = game(), f = frame();
  const atEnd = ply === lastPly();

  el('players').innerHTML =
    `<span class="turn-dot" style="background:#101216"></span>${g.blackName}` +
    ` <span class="muted">vs</span> ` +
    `<span class="turn-dot" style="background:#f0f2f4"></span>${g.whiteName}`;
  el('outcome').textContent = `結果: ${g.outcome} (${g.blackDiscs} - ${g.whiteDiscs})`;
  el('plyText').textContent = `${ply} / ${lastPly()} 手`;
  el('turnText').innerHTML = atEnd
    ? '<span class="muted">終局</span>'
    : `<span class="turn-dot" style="background:${f.player === 1 ? '#101216' : '#f0f2f4'}"></span>` +
      `${f.player === 1 ? '黒' : '白'}の手番`;
  el('lastMove').textContent = ply === 0 ? '開始局面' : `直前の手: ${f.label}`;

  const buttons = el('moveList').children;
  for (let i = 0; i < buttons.length; i++) buttons[i].classList.toggle('active', i === ply);
  if (buttons[ply] && !playing) buttons[ply].scrollIntoView({ block: 'nearest' });
}

function renderSeek() {
  const ratio = lastPly() ? position / lastPly() : 0;
  el('seekFill').style.width = (100 * ratio) + '%';
  el('seekKnob').style.left = (100 * ratio) + '%';
  el('timeText').textContent = `${ply} / ${lastPly()}`;
}

function updatePlayButton() {
  const atEnd = position >= lastPly();
  el('play').innerHTML = playing ? '&#10073;&#10073;' : (atEnd ? '&#8635;' : '&#9654;');
  el('play').title = playing ? '一時停止 (Space)' : (atEnd ? 'もう一度再生 (Space)' : '再生 (Space)');
}

function render() {
  renderBoard();
  renderInfo();
  renderSeek();
  updatePlayButton();
}

// --- 再生 -----------------------------------------------------------------

function showPly(n) {
  if (n === ply) return;
  ply = n;
  renderBoard();
  renderInfo();
}

function tick(ts) {
  if (!playing) return;
  if (lastTs === null) lastTs = ts;
  position = clamp(position + (ts - lastTs) / msPerMove(), 0, lastPly());
  lastTs = ts;
  showPly(Math.floor(position + 1e-9));
  renderSeek();
  if (position >= lastPly()) { pause(); return; }
  raf = requestAnimationFrame(tick);
}

function play() {
  if (playing) return;
  if (position >= lastPly()) { position = 0; showPly(0); renderSeek(); }
  playing = true;
  lastTs = null;
  updatePlayButton();
  raf = requestAnimationFrame(tick);
}

function pause() {
  if (raf !== null) cancelAnimationFrame(raf);
  raf = null;
  playing = false;
  lastTs = null;
  updatePlayButton();
}

function togglePlay() { playing ? pause() : play(); }

function seekTo(n) {
  position = clamp(Math.round(n), 0, lastPly());
  showPly(position);
  renderSeek();
  updatePlayButton();
}

function step(delta) { pause(); seekTo(ply + delta); }

// --- シークバーの操作 -----------------------------------------------------

function plyFromEvent(e) {
  const rect = el('seekTrack').getBoundingClientRect();
  const ratio = rect.width ? clamp((e.clientX - rect.left) / rect.width, 0, 1) : 0;
  return Math.round(ratio * lastPly());
}

const seek = el('seek');

function showTip(e) {
  const tip = el('seekTip');
  const rect = seek.getBoundingClientRect();
  tip.style.display = 'block';
  tip.textContent = frames()[plyFromEvent(e)].label;
  tip.style.left = clamp(e.clientX - rect.left, 28, Math.max(28, rect.width - 28)) + 'px';
}

function hideTip() { el('seekTip').style.display = 'none'; }

function startDrag(e) {
  if (e.button != null && e.button !== 0) return;   // 左ボタン以外は無視
  if (e.preventDefault) e.preventDefault();         // ドラッグ中に文字が選択されるのを防ぐ
  dragging = true;
  resumeAfterDrag = playing;
  pause();
  seek.classList.add('dragging');
  seekTo(plyFromEvent(e));
  showTip(e);
}

function moveDrag(e) {
  if (!dragging) return;
  seekTo(plyFromEvent(e));
  showTip(e);
}

function endDrag() {
  if (!dragging) return;
  dragging = false;
  seek.classList.remove('dragging');
  hideTip();
  if (resumeAfterDrag && position < lastPly()) play();
}

// つまみを掴んだあとはバーの外へ出ても追従させたいので、
// 移動と終了は seek ではなく document 側で拾う。
seek.addEventListener('pointerdown', startDrag);
document.addEventListener('pointermove', moveDrag);
document.addEventListener('pointerup', endDrag);
document.addEventListener('pointercancel', endDrag);
seek.addEventListener('pointermove', (e) => { if (!dragging) showTip(e); });
seek.addEventListener('pointerleave', () => { if (!dragging) hideTip(); });

el('play').onclick = togglePlay;
el('restart').onclick = () => { pause(); seekTo(0); play(); };
el('speed').onchange = () => { lastTs = null; };

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') step(-1);
  else if (e.key === 'ArrowRight') step(1);
  else if (e.key === 'Home') { pause(); seekTo(0); }
  else if (e.key === 'End') { pause(); seekTo(lastPly()); }
  else if (e.key === 'ArrowUp') { if (gameIndex > 0) selectGame(gameIndex - 1); }
  else if (e.key === 'ArrowDown') { if (gameIndex < DATA.games.length - 1) selectGame(gameIndex + 1); }
  else if (e.key === ' ') { e.preventDefault(); togglePlay(); }
});

el('speed').value = String(DATA.speedMs);
buildGameSelect();
selectGame(0, DATA.autoplay);
</script>
</body>
</html>
"""
