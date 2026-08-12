"""対局画面（1枚のHTML）。tools/play_server.py が配信する。

ビジュアライザ（tools/othello/viewer.py）と同じ見た目の系統にしてある。
"""

PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>オセロ — エージェントと対局</title>
<style>
  :root {
    --bg: #f4f5f7; --panel: #ffffff; --text: #1c1f23; --muted: #6b7280;
    --line: #d9dce1; --felt: #1f7a4d; --felt-line: #17603c; --accent: #2f6feb;
    --win: #1baf7a; --loss: #e34948;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #14171c; --panel: #1c2027; --text: #e8eaed; --muted: #9aa2ad;
      --line: #2e343d; --felt: #1a6b44; --felt-line: #124d31; --accent: #6a9bff;
      --win: #199e70; --loss: #e66767;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif;
  }
  h1 { font-size: 18px; margin: 0 0 16px; font-weight: 600; }
  .wrap { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; max-width: 1020px; margin: 0 auto; }
  .col-board { flex: 1 1 440px; min-width: 320px; }
  .col-side { flex: 0 1 320px; min-width: 280px; display: flex; flex-direction: column; gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px; }
  .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; margin-bottom: 8px; }

  .board-outer { background: var(--felt); border-radius: 10px; padding: 26px 8px 8px 26px; position: relative; }
  .board { display: grid; grid-template-columns: repeat(8, 1fr); gap: 1px; background: var(--felt-line);
           border: 1px solid var(--felt-line); aspect-ratio: 1/1; }
  .cell { background: var(--felt); position: relative; display: flex; align-items: center; justify-content: center; }
  .cell.playable { cursor: pointer; }
  .cell.playable:hover { background: #2a8f5c; }
  .disc { width: 78%; height: 78%; border-radius: 50%; }
  .disc.b { background: radial-gradient(circle at 32% 28%, #55595f, #101216 70%); }
  .disc.w { background: radial-gradient(circle at 32% 28%, #ffffff, #c9ccd1 72%); }
  .disc.flip { animation: pop .3s ease; }
  @keyframes pop { from { transform: scale(.5); } to { transform: scale(1); } }
  .hint { width: 26%; height: 26%; border-radius: 50%; background: rgba(255,255,255,.45); }
  .cell.last::after { content:""; position:absolute; inset:6%; border:2px solid #ffd54a; border-radius:4px; }
  .coord { position: absolute; color: rgba(255,255,255,.75); font-size: 11px; font-variant-numeric: tabular-nums; }
  .board.thinking { opacity: .65; pointer-events: none; }

  .scorebar { display: flex; height: 26px; border-radius: 5px; overflow: hidden; border: 1px solid var(--line); margin-top: 12px; }
  .scorebar div { display: flex; align-items: center; font-size: 13px; font-variant-numeric: tabular-nums; transition: width .2s ease; }
  .sb-b { background: #23262b; color: #fff; padding-left: 8px; }
  .sb-w { background: #e6e8ea; color: #23262b; justify-content: flex-end; padding-right: 8px; }

  .status { margin-top: 12px; font-size: 14px; min-height: 24px; display: flex; align-items: center; gap: 8px; }
  .dot { width: 12px; height: 12px; border-radius: 50%; border: 1px solid var(--line); display: inline-block; }
  .msg { color: var(--muted); font-size: 13px; }
  .result { font-size: 16px; font-weight: 600; }
  .result.win { color: var(--win); } .result.loss { color: var(--loss); }

  button, select {
    background: var(--panel); color: var(--text); border: 1px solid var(--line);
    border-radius: 7px; padding: 8px 12px; font-size: 13px; cursor: pointer; font-family: inherit;
  }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button:hover:not(:disabled) { filter: brightness(1.08); }
  button:disabled { opacity: .45; cursor: default; }
  select { width: 100%; }
  .row { display: flex; gap: 8px; align-items: center; }
  .row + .row { margin-top: 10px; }
  .grow { flex: 1; }

  table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { border-bottom: 1px solid var(--line); padding: 5px 6px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 500; }
  .win-cell { color: var(--win); } .loss-cell { color: var(--loss); }
  .agent-desc { font-size: 12px; color: var(--muted); margin-top: 6px; min-height: 32px; }
  .moves { font-size: 12px; color: var(--muted); word-break: break-all; max-height: 72px; overflow-y: auto; }
</style>
</head>
<body>
<h1>オセロ — エージェントと対局</h1>
<div class="wrap">
  <div class="col-board">
    <div class="board-outer" id="boardOuter"><div class="board" id="board"></div></div>
    <div class="scorebar"><div class="sb-b" id="sbB">2</div><div class="sb-w" id="sbW">2</div></div>
    <div class="status" id="status"></div>
    <div class="msg" id="message"></div>
  </div>

  <div class="col-side">
    <div class="card">
      <div class="label">対局を始める</div>
      <div class="row"><select id="agent"></select></div>
      <div class="agent-desc" id="agentDesc"></div>
      <div class="row">
        <select id="color" style="flex:1">
          <option value="black">自分が黒（先手）</option>
          <option value="white">自分が白（後手）</option>
        </select>
        <button class="primary" id="start">開始</button>
      </div>
    </div>

    <div class="card">
      <div class="label">成績</div>
      <table id="summary"><tbody></tbody></table>
    </div>

    <div class="card">
      <div class="label">直近の対局</div>
      <table id="history"><tbody></tbody></table>
    </div>

    <div class="card">
      <div class="label">棋譜</div>
      <div class="moves" id="notation">-</div>
    </div>
  </div>
</div>

<script>
const el = (id) => document.getElementById(id);
let state = null, gameId = null, agents = [], busy = false, prevCells = null;

const api = async (path, body) => {
  const res = await fetch(path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  } : undefined);
  return res.json();
};

function buildBoard() {
  const board = el("board");
  board.innerHTML = "";
  for (let i = 0; i < 64; i++) {
    const cell = document.createElement("div");
    cell.className = "cell";
    cell.dataset.square = i;
    cell.innerHTML = "<div></div>";
    cell.onclick = () => play(i);
    board.appendChild(cell);
  }
  const outer = el("boardOuter");
  outer.querySelectorAll(".coord").forEach(n => n.remove());
  for (let i = 0; i < 8; i++) {
    const top = document.createElement("div");
    top.className = "coord"; top.textContent = String.fromCharCode(97 + i);
    top.style.left = `calc(26px + (100% - 34px) * ${(i + 0.5) / 8})`;
    top.style.top = "8px"; top.style.transform = "translateX(-50%)";
    outer.appendChild(top);
    const left = document.createElement("div");
    left.className = "coord"; left.textContent = i + 1;
    left.style.top = `calc(26px + (100% - 34px) * ${(i + 0.5) / 8})`;
    left.style.left = "9px"; left.style.transform = "translateY(-50%)";
    outer.appendChild(left);
  }
}

function render() {
  if (!state) return;
  const cells = el("board").children;
  const legal = new Set(state.legal || []);
  for (let i = 0; i < 64; i++) {
    const cell = cells[i], mark = cell.firstChild, c = state.cells[i];
    cell.classList.toggle("last", state.lastMove === i);
    cell.classList.toggle("playable", legal.has(i));
    const flipped = prevCells && prevCells[i] !== "." && prevCells[i] !== c;
    if (c === ".") mark.className = legal.has(i) ? "hint" : "";
    else mark.className = "disc " + c + (flipped ? " flip" : "");
  }
  prevCells = state.cells;

  const total = state.black + state.white;
  el("sbB").style.width = (100 * state.black / total) + "%";
  el("sbW").style.width = (100 * state.white / total) + "%";
  el("sbB").textContent = state.black; el("sbW").textContent = state.white;

  const humanBlack = state.humanColor === 1;
  const status = el("status");
  if (state.terminal) {
    const label = {win: "あなたの勝ち", loss: "あなたの負け", draw: "引き分け"}[state.humanResult];
    status.innerHTML = `<span class="result ${state.humanResult}">${label}</span>`
      + `<span class="msg">${state.black} - ${state.white} / ${state.agentLabel}</span>`;
  } else if (busy) {
    status.innerHTML = `<span class="dot" style="background:${humanBlack ? '#f0f2f4' : '#101216'}"></span>`
      + `<span>${state.agentLabel} が考えています…</span>`;
  } else {
    status.innerHTML = `<span class="dot" style="background:${humanBlack ? '#101216' : '#f0f2f4'}"></span>`
      + `<span>あなたの番です（${humanBlack ? "黒" : "白"}）</span>`;
  }
  el("message").textContent = state.message || "";
  el("notation").textContent = state.notation || "-";
  el("board").classList.toggle("thinking", busy);
}

async function play(square) {
  if (busy || !state || state.terminal || !state.humanToMove) return;
  if (!(state.legal || []).includes(square)) return;
  busy = true; render();
  const res = await api("/api/move", {gameId, square});
  busy = false;
  if (res.error) { el("message").textContent = res.error; return; }
  state = res; render();
  if (state.terminal) refreshHistory();
}

async function start() {
  busy = true;
  const res = await api("/api/new", {agent: el("agent").value, color: el("color").value});
  busy = false;
  if (res.error) { el("message").textContent = res.error; return; }
  gameId = res.gameId; state = res; prevCells = null; render();
}

async function refreshHistory() {
  const data = await api("/api/history");
  const summary = el("summary").querySelector("tbody");
  summary.innerHTML = "<tr><th>相手</th><th>Elo</th><th>勝</th><th>負</th><th>分</th><th>勝率</th></tr>"
    + (data.summary.length ? data.summary.map(s => `<tr><td>${s.label}</td>`
      + `<td>${s.elo ?? "-"}</td><td class="win-cell">${s.win}</td>`
      + `<td class="loss-cell">${s.loss}</td><td>${s.draw}</td>`
      + `<td>${(s.rate * 100).toFixed(0)}%</td></tr>`).join("")
      : `<tr><td colspan="6" style="color:var(--muted)">まだ対局がありません</td></tr>`);

  const history = el("history").querySelector("tbody");
  history.innerHTML = data.games.slice(0, 12).map(g => {
    const mark = {win: '<span class="win-cell">○</span>', loss: '<span class="loss-cell">●</span>', draw: "△"}[g.result] || "-";
    return `<tr><td>${g.label}</td><td>${g.humanColor === "black" ? "黒" : "白"}</td>`
      + `<td>${g.black}-${g.white}</td><td>${mark}</td></tr>`;
  }).join("") || `<tr><td style="color:var(--muted)">-</td></tr>`;
}

async function init() {
  buildBoard();
  const data = await api("/api/agents");
  agents = data.agents;
  el("agent").innerHTML = agents.map(a =>
    `<option value="${a.name}">${a.label}${a.elo != null ? `（Elo ${a.elo}）` : ""}</option>`).join("");
  if (agents.length) el("agent").value = agents[0].name;
  const showDesc = () => {
    const a = agents.find(x => x.name === el("agent").value);
    el("agentDesc").textContent = a ? a.description : "";
  };
  el("agent").onchange = showDesc; showDesc();
  el("start").onclick = start;
  await refreshHistory();
  await start();
}
init();
</script>
</body>
</html>
"""
