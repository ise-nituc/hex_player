# Hex Player

5x5 のボードゲーム「ヘックス」を Flet の画面で遊べる Python アプリケーションです。人間同士の対戦だけでなく、強化学習エージェントやヒューリスティック探索エージェントとの対戦、AI 同士の自動対戦もできます。

## 1. 主な機能

- 5x5 ヘックスのGUI対戦
- 赤と青それぞれに「人」「強化学習」「ヒューリスティック」を選択
- DQN で学習した強化学習モデルを使用
- MCTS 風のヒューリスティック探索プレイヤーを使用
- AI 同士の対戦では、ゲーム終了後に自動で次の対局を開始
- WSL 環境ではブラウザ表示へ自動切り替え

## 2. 必要環境

- Windows、macOS、または Linux
- Python 3.10 以降
- 仮想環境の利用を推奨

GPU は必須ではありません。同梱の `src/agent/best_model.pt` は CPU でも動作します。ただし、モデルの再学習を行う場合は、PCの性能によって時間がかかります。

## 3. セットアップ

### 3.1. リポジトリへ移動

PowerShell の例：

```powershell
cd C:\path\to\hex_player
```

### 3.2. 仮想環境を作成

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux の例：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3.3. 依存パッケージをインストール

`requirements.txt` からインストールします。

```powershell
python -m pip install -r requirements.txt
```

最小構成で試す場合は、主に次のパッケージが必要です。

```powershell
python -m pip install flet torch
```

## 4. 実行方法

リポジトリのルートディレクトリから実行します。

```powershell
python src/main.py
```

起動すると、ヘックスの画面が表示されます。赤と青のプレイヤーをそれぞれ選択して遊んでください。

| モード | 内容 |
|---|---|
| 人 | クリックして手を置くプレイヤー |
| 強化学習 | DQN モデルを使うプレイヤー |
| ヒューリスティック | 探索と評価関数を使うプレイヤー |

赤は左から右、青は上から下へ自分の色の石をつなげると勝ちです。

> [!NOTE]
> `src/agent/best_model.pt` が存在する場合は、その学習済みモデルを読み込みます。モデルが存在しない、または設定と合わない場合は、起動時に DQN の学習を行います。

## 5. 操作方法

### 5.1. プレイヤーを選ぶ

画面左側で、赤と青のプレイヤーを選択できます。

- 人 vs 人：通常の対人戦
- 人 vs 強化学習：学習済みモデルとの対戦
- 人 vs ヒューリスティック：探索プレイヤーとの対戦
- 強化学習 vs ヒューリスティック：AI 同士の自動対戦

両方のプレイヤーを AI にすると、1局が終わったあと数秒後に自動で次の対局が始まります。

### 5.2. 石を置く

自分の番になったら、空いているマスをクリックします。すでに石が置かれているマスや、AI の手番ではクリックできません。

### 5.3. やり直す

`やり直す` ボタンを押すと、現在の対局を最初からやり直せます。

## 6. チューニング

主要な設定値は [`src/main.py`](src/main.py) にまとまっています。

```python
board_size = 5
hidden_size = 128
training_epochs = 10_000
mask_mcts_iterations = 10
target_update_interval = 25
training_mcts_iterations = 10
imitation_pretrain_games = 1_000
heuristic_mcts_iterations = 10
imitation_pretrain_epochs = 10
```

### 6.1. 探索の強さと速度

#### `heuristic_mcts_iterations`

ヒューリスティックプレイヤーの探索回数です。

- 値を上げる：手は強くなりやすいが、1手が遅くなる
- 値を下げる：高速になるが、手の品質は下がりやすい
- 調整例：`10`、`80`、`160`

AI の応答が遅い場合は、まず `10` ～ `40` 程度で試してください。

#### `mask_mcts_iterations`

強化学習プレイヤーが候補手を絞るときの探索回数です。

- 値を上げる：候補手の選び方が安定しやすい
- 値を下げる：推論が軽くなる
- 調整例：`5` ～ `40`

### 6.2. 学習設定

#### `training_epochs`

学習済みモデルがない場合に、DQN を何エピソード学習するかを指定します。

```python
training_epochs = 10_000
```

短時間で動作確認したい場合は、`100` や `500` など小さい値に変更してください。ただし、学習回数が少ないモデルは弱くなります。

#### `imitation_pretrain_games`

DQN の本学習前に、ヒューリスティックプレイヤーの手を使って事前学習するゲーム数です。

```python
imitation_pretrain_games = 1_000
```

起動時の学習時間を短くしたい場合は、この値を下げてください。

### 6.3. ボードサイズ

現在の画面と同梱モデルは 5x5 用です。

```python
board_size = 5
```

ボードサイズを変更する場合は、学習済みモデルも同じサイズで作り直す必要があります。また、画面側の `HexEnv(size=5)` も同じサイズに合わせて変更してください。

## 7. ディレクトリ構成

```text
hex_player/
├── README.md
├── README_template.md
├── requirements.txt
└── src/
    ├── main.py
    ├── agent/
    │   ├── best_model.pt
    │   └── deep_q_network.py
    ├── environment/
    │   └── hex.py
    ├── heuristic/
    │   ├── __init__.py
    │   └── mcts.py
    └── interface/
        └── flet.py
```
