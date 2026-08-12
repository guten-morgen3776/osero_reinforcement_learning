# tools/othello — オセロのルールエンジンとビジュアライザ

強化学習エージェントを載せるための土台。**依存は numpy のみ**（ビジュアライザは標準ライブラリだけで動く）。

```
tools/othello/
  board.py    ルール本体(ビットボード)。Board が局面を表すイミュータブルなクラス
  game.py     対局の進行、棋譜(GameRecord)、連続対局(play_match)
  agents.py   ベースラインのエージェント(random / greedy / positional / minimax / alphabeta / human)
  search.py   ベンチマーク用の高速アルファベータ探索(置換表・反復深化・終盤完全読み)
  render.py   ターミナル表示
  viewer.py   棋譜を再生する自己完結HTMLの生成
  perft.py    ルール実装の検証用(既知の値と照合)
  cli.py      コマンドライン
tools/tests/test_othello.py   テスト
```

## クイックスタート

```bash
# エージェント同士を10局対戦させて、HTMLビューアに書き出してブラウザで開く
python -m tools.othello.cli play --black positional --white random --games 10 --html games.html --open

# ターミナルで1手ずつ観戦
python -m tools.othello.cli play --black minimax3 --white greedy --watch --delay 0.2

# 自分で対局する（着手は d3 のように入力）
python -m tools.othello.cli human --agent minimax3

# 速度計測 / ルール検証
python -m tools.othello.cli bench --games 300
python -m tools.othello.cli perft --depth 7

# 保存した棋譜(JSONL)からビューアを作り直す
python -m tools.othello.cli play --games 50 --records games.jsonl
python -m tools.othello.cli show games.jsonl --html games.html --open
```

テスト:

```bash
python tools/tests/test_othello.py            # pytest不要
OTHELLO_SLOW_TESTS=1 python tools/tests/test_othello.py   # perft depth 8 まで検証
```

## ビジュアライザ

`write_html()` は外部依存ゼロの1枚のHTMLを吐く。ブラウザで開くと**動画プレイヤーのUI**で対局が流れる。

- **つまみをドラッグしてスライドさせると、盤面がその局面まで動く**（動画のシークと同じ操作）。ポインタがバーの外へ出ても追従し、ドラッグ中はその手のラベルが吹き出しで出る
- 再生ボタンを押すと自動再生（バーは連続的に進む）。速度は 0.25x〜12x、終端まで行くとリプレイボタンに変わる。再生中にドラッグした場合は、離した時点でそこから再生が続く
- 開いた直後は停止状態（`autoplay=True` で自動再生にできる）
- ↑ ↓ で対局を切り替え（複数局を1ファイルにまとめられる）、Space で再生・一時停止、← → で1手ずつ、Home・End で最初と最後へ
- 直前の手をハイライト、裏返った石をアニメーション、合法手を点で表示、石数バー、パスの位置はシークバー上に印、棋譜クリックでジャンプ

```python
from tools.othello import play_game, RandomAgent, write_html

records = [play_game(RandomAgent(i), RandomAgent(i + 100)) for i in range(20)]
write_html(records, "games.html", title="学習1000ステップ時点の対局", open_browser=True)

# 自動再生を切る / 1手あたりの再生速度(ms)を変える
write_html(records, "games.html", autoplay=False, speed_ms=250)
```

学習ループの途中経過を眺めたいだけなら、ターミナル表示のほうが手軽:

```python
from tools.othello import TerminalWatcher, play_game
play_game(agent_a, agent_b, on_step=TerminalWatcher(delay=0.3))
```

## 強化学習から使う

エージェントは `select(board) -> マス番号` を持つオブジェクトなら何でもよい（`BaseAgent` の継承は必須ではない）。

```python
from tools.othello import FunctionAgent, make_agent, play_match

# 学習中のポリシーを対局に差し込む
policy_agent = FunctionAgent(lambda b: my_policy(b), name="dqn-step1000")

# ベースライン相手に評価（先後を1局ごとに入れ替える）
result = play_match(policy_agent, make_agent("random"), games=100)
print(result.summary())   # → 勝率など。引き分けは0.5勝として集計
```

自己対戦でデータを集める最小ループ:

```python
board = Board.initial()
trajectory = []
while not board.is_terminal:
    board = board.pass_if_needed()      # 打てない側は自動でパス
    if board.is_terminal:
        break
    obs = board.to_planes()             # (3, 8, 8) float32: 自分の石/相手の石/合法手
    move = policy(obs, board.legal_moves())
    trajectory.append((obs, move, board.player))
    board = board.play(move)

# 報酬は終局後に各手番視点で割り当てる (+1 / 0 / -1)
rewards = [board.result_for(player) for _, _, player in trajectory]
```

覚えておくとよいAPI:

| 用途 | API |
| --- | --- |
| 初期局面 | `Board.initial(size=8)` |
| 合法手 | `board.legal_moves()` → マス番号のリスト / `board.legal_mask` → ビットマスク |
| 着手 | `board.play(sq)` → 新しい `Board`（元の局面は変わらない） |
| パス | 合法手が無いときだけ `board.play(PASS)`、または `board.pass_if_needed()` |
| 終局判定 | `board.is_terminal`, `board.winner()`, `board.result_for(player)` |
| NN入力 | `board.to_planes()` (3,N,N) float32 / `board.to_array()` (N,N) int8 |
| 局面のキー | `board.key` （`(black, white, player)`。dictのキーにできる） |
| 表記 | `square_name(sq)` → `"d3"` / `parse_square("d3")` → マス番号 |

マス番号は `row * size + col`（0が左上のa1、63が右下のh8）。石は黒=+1、白=-1。

## 実装と性能

- 盤面は**ビットボード**（黒・白それぞれのビットマスク）。合法手生成は8方向の並列シフト、`lru_cache` で同一局面の再計算を省いている。
- `Board` は frozen dataclass でイミュータブル。`play()` は新しい局面を返すので、MCTS のように局面を持ち回っても安全（中身は int なのでコピーは安い）。
- 盤面サイズは可変（4以上の偶数）。計算が重くなったら `--size 6` に落とせる。ルール・表記・ビューアすべて追従する。

このPC（GPUなし）での実測:

| | 値 |
| --- | --- |
| ランダム自己対戦 | 約1,100局/秒（8x8）、約2,800局/秒（6x6） |
| minimax 1手あたり | depth2: 0.2ms / depth3: 0.9ms / depth4: 3.0ms / depth5: 13ms |

ベースラインの強さ（各20局、先後入替え、行の勝率）:

| | random | greedy | positional | minimax2 |
| --- | --- | --- | --- | --- |
| random | - | 35% | 10% | 5% |
| greedy | 72% | - | 10% | 5% |
| positional | 95% | 80% | - | 10% |
| minimax2 | 90% | 100% | 78% | - |

`greedy`（一番多く裏返せる手を選ぶ）が弱いのはオセロらしい性質で、学習が進んでいるかの目安になる。まずは `random` に勝てるか、次に `positional` に勝てるか、という順で見るとよい。

## 強いベンチマーク: `AlphaBetaAgent`

`minimax*` は Board オブジェクトを毎手生成するため深く読めない。強い相手が要るときは
`search.py` の高速探索（ビットボード直接操作・置換表・反復深化・終盤完全読み）を使う。

```python
from tools.othello import AlphaBetaAgent, make_agent

agent = AlphaBetaAgent(depth=6, endgame_empties=12)
agent = make_agent("ab6")          # ab4 / ab6 / ab8 / ab10 が登録済み
```

| | 1手あたり | 1局あたり | 用途 |
| --- | --- | --- | --- |
| `minimax4`（既存） | 10 ms | 0.3 秒 | |
| `ab4` | 8 ms | 0.25 秒 | 学習中の定期評価 |
| `ab6` | 85 ms | 2.5 秒 | 標準の物差し（60局で2.5分） |
| `ab8` | 930 ms | 28 秒 | 最終評価のみ |

強さの階段（序盤6手ランダム化）:

| 対戦 | 勝率 |
| --- | --- |
| `ab4` vs `minimax4` | **92%**（55勝4敗1分 / 60局） |
| `ab6` vs `ab4` | **89%**（35勝4敗1分 / 40局） |
| `ab8` vs `ab6` | **93%**（13勝1敗 / 14局） |

深さ2つぶんごとに9割方勝つ、きれいな階段になっている。同じ depth 4 でも
`ab4` が `minimax4` に92%勝つのは、評価関数（着手可能数・開放度）と終盤完全読みの差。

`endgame_empties` は終盤完全読みを始める空きマス数。この範囲では**厳密に最善手を返す**
（テストで総当たりの厳密解と照合している）。判定はルートで1回だけ行う。木の内部で判定すると
葉に着くたびに全読みが走り、1手に数十秒かかるので注意。

### 決定的なエージェントを測るときは序盤をランダム化する

`AlphaBetaAgent` は決定的（同じ局面なら必ず同じ手）。**決定的なエージェントどうしを
そのまま対戦させると、何局やっても先手番・後手番の2局しか違う棋譜が生まれず、勝率が
0% / 50% / 100% に張り付く**。`RandomOpeningAgent` で序盤を散らすこと。

```python
from tools.othello import RandomOpeningAgent, play_match

play_match(
    RandomOpeningAgent(agent_a, plies=6, seed=1),
    RandomOpeningAgent(agent_b, plies=6, seed=2),
    games=200,
)
```

## ルールの正しさ

標準ルール（初期配置は中央4石で黒先、打てる手が無ければパス、両者パスで終局、石数の多い方が勝ち、同数なら引き分け）を実装している。

検証には **perft**（指定深さまでの合法手の並べ方の総数）を使い、公開されている既知の値と一致することを確認済み:

```
depth 1:            4    depth 5:         1,396
depth 2:           12    depth 6:         8,200
depth 3:           56    depth 7:        55,092
depth 4:          244    depth 8:       390,216
```

このほか、8方向の裏返し・空きマスを挟んだ非合法手・パス・終局判定・引き分け・6x6盤などをテストで押さえている。
