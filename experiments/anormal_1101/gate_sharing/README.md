# G1　どの重みを時間尺度ごとに独立にするか

[計画](PLAN.md)をコミット `73a8795`、学習用の実装を `bed8004` で固定した。開発用の1101-v1で、入力ゲート i、忘却ゲート f、候補値 g、出力ゲート o の4か所のうち、共有を解く部分を変える。全16通りを同じ初期値と隠れ幅で比較する。

## 共有をどう実装したか

`none` は全て共有、`ifgo` は全て独立。文字を含む部分だけ独立にする。例えば `ig` は入力ゲートと候補値を尺度ごとに分け、忘却ゲートと出力ゲートを全尺度で共有する。いずれの条件でも三つのLSTMの隠れ状態とセル状態は別々に計算する。単一型 `single` は日、時間、5分の順に一本の系列として読み、境界で出力を取り出す。`weekday` は曜日・時刻統計を表す。

中間の14通りでは、[行を選ぶ処理](gates.py)で、共有する行については全ての呼び出しで一つのパラメータを参照する。共有行の勾配は三つの系列からの勾配の和となる。独立な行にはその系列からの勾配だけが入る。勾配を合算した後で全体の勾配ノルムを制限する。両者の更新、初期の出力、学習を1回進めた後の推論について、[テスト](../tests/test_gate_sharing.py)で各条件を確認する。

推論用には各系列の行列を展開し、通常の `MultiRate` に読み込めるようにした。共有行が異なる値になっていないかを検査する。隠れ幅32のため、行を分ける要素が1個増えるごとに、学習できるパラメータ数は4,736個増える。配布するモデルファイルの重みの格納数 `parameters` には展開したコピーが含まれる。独立に学習できる数は `free_parameters` を参照する。

## 予測と集計を再現する

リポジトリ直下、初回と同じLinux CPUの環境で行う。必要なデータは初回の開発用ZIPとG1のZIPに含まれる。最終年、実データ、別の実験の重み、文章の再変換は不要。2回目以降は作成済みの入力を再利用できる。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-g1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-g1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.gate_sharing.forecast" "$WORK/prefix" "$WORK/g1" --replay
python -m "$P.gate_sharing.results" "$WORK/prefix" "$WORK/g1"
```

`forecast` では、52モデルについて、逸脱の確率、ID、候補の類似度、次点との差、主観推定の5配列をそれぞれ検査する。全ての配列の型、形状、値のバイト列が一致したときに `tables/replay.json` を作成する。推論の所要時間には元の実行時の値を使う。`results` で開発期間の正解と判定を照合し、保存した数表が再現されることを確かめる。

## 追加の45試行を学習から実行する

```bash
G=$(mktemp -d)
python -m "$P.gate_sharing.study" "$WORK/prefix" "$G" calibrate --controls "$WORK/g1"
python -m "$P.gate_sharing.forecast" "$WORK/prefix" "$G"
python -m "$P.gate_sharing.results" "$WORK/prefix" "$G" --zip new-g1.zip
```

`--controls` で読み込むのは、先に報告した全共有・全独立の各3シードと統計方式1試行の保存物だけ。初回の設定とモデルの照合値を検査する。元の1101-v1の学習用ディレクトリにこの7試行が残っていれば、そのディレクトリを `"$WORK/prefix"` の代わりに指定して `--controls` を省略してもよい。新しい試行は全て初期値から学習する。

学習を中断した場合には、同じ作業先で同じコマンドを再度実行する。`--seeds 37`、`--seeds 73`、`--seeds 127` で別々に実行した場合は、全て終了した時点で `python -m "$P.gate_sharing.study" "$WORK/prefix" "$G" seal` を実行する。選択の固定に成功するまで、新たな開発予測は行えない。学習した時刻や所要時間は再実行すると変わる。

## 表の読み方

- `seeds.csv` には各試行の成績と所要時間を記録する。`people.csv` は各人物の3尺度の混同行列とF1、`long_events.csv` は長期の事例別の検出結果を含む。評価期間の境界をまたぐ事例は遅延集計から外す。
- `intervals.csv` の `model` は各設定の値、`control` は独立型から各対照または最良対照を引いた値。最良対照は抽出ごとに選び直す。シード間標準偏差だけは、全シードで平均したときの最良対照に固定する。曜日・時刻統計の繰り返しを別の試行として数えない。
- `same_size` は、パラメータ数が等しい組合せ同士を比べた27通りの差。中心の比較は `label=f-g` かつ `scope=macro`。`joint_lo` と `joint_hi` は27個のMacro-F1差を同時に取り扱う区間。単位はF1の差であり、ポイント表示には100を掛ける。
- `allocation` は共有を解く順番24通りで順に一つずつ共有を解いたときの差を平均したもの。4値の和は全独立と全共有の差になる。`interaction` はある部分の共有を解く効果が、もう一つの部分の共有を解くことでどれだけ変わったかを表す。他の2要素の4設定で等しく平均する。計算は [effects.py](effects.py) を参照。
