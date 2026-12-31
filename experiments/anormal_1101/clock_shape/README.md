# C1　日系列のどの時刻に変化があったかを比較する

[計画](PLAN.md)をコミット `b0ed103` に保存し、`6394f16` で追加学習を始めた。参加者ごとの時間単位の偏差は、初回の共通設定r39を使う。過去の各24時間で、時刻による変化の大きさを2周期分計算し、その大きさだけを使う場合と、時刻も残す場合を比べる。

## 重みから再生する

初回と同じLinuxのCPU環境を使い、リポジトリ直下で実行する。開発用データとC1のZIPを用意する。初回のr39とW1の通常の追加学習の重み・推定値もC1に含めた。初回の最終年や別途の文章エンコーダーは使わない。出力先は書き込める新しいディレクトリにする。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-c1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-c1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.clock_shape.study" "$WORK/prefix" "$WORK/c1" replay
python -m "$P.clock_shape.results" "$WORK/prefix" "$WORK/w1" "$WORK/c1"
```

`replay` はC1の30モデルから2033年7〜12月の判定前の確率とIDなどの補助出力を計算する。型、形状と全てのバイトが一致しなければ停止する。`results` は比較に使ったr39とW1の保存済み出力も読み、4表と照合記録を作り直す。元の2条件の重みからの再生については[W1の手順](../weekly_pairs/README.md)を参照する。C1にはW1のうち使った部分しか含まれない。

## 学習し直す

入力と特徴量の準備を上記のとおり済ませる。次のコマンドで、C1の係数や閾値を読み込まず、r39の重みから追加学習できる。

```bash
C1=$(mktemp -d)
python -m "$P.clock_shape.study" "$WORK/prefix" "$C1" calibrate
python -m "$P.clock_shape.study" "$WORK/prefix" "$C1" evaluate
python -m "$P.clock_shape.results" "$WORK/prefix" "$WORK/w1" "$C1" --zip new-c1.zip
```

- `calibrate` は、各モデルの追加前の校正確率のハッシュ、閾値、校正成績を照合する。ニューラル方式は各エポック終了時に乱数、重み、最適化状態と現在までの最良モデルを保存する。中断後は同じコマンドで再開できる。
- 乱数を分けて実行する場合は、`calibrate` に `--seeds 37` のように指定する。統計方式の指定は0。全て終わった後に `--seeds` なしで同じコマンドを実行すると、完了済みのモデルは照合だけを行い、最後に全モデルを固定する。メモリに余裕があれば `--jobs 2` なども指定できる。
- `plan.json` に入力と学習手順、`lock.json` に全モデルの重みと学習記録、`estimates.json` に開発予測のハッシュを保存する。`evaluate` は固定が終わっていなければ停止する。開発の正解を使うのは最後の `results` だけである。
- 一般のr39の推論と区別するため、C1は別のチェックポイント形式にした。読み込み関数は `clock_shape.training.load_model`、追加系列の構築は `clock_shape.shape.ClockBank`。研究用のオフライン処理で、本番機に送信しない。

## 表の読み方

- `seeds.csv` は5条件と4方式について、統計は1回、各LSTMは3シードを示す。曜日・時刻統計は元のr39を base、repeat で共用する。各LSTMの学習時間はC1とrepeatでは追加学習分。新しい時刻の系列の作成時間は `prepare_s` に分けた。処理時間には同じCPUで並行していた学習や再推論の影響がある。
- `intervals.csv` の `setting=clock-relative`、`scope=macro`、`contrast=independent` が中心の結果。最後を `independent-shared` にすると独立型と共有型の差の差になる。単独条件の `independent-best` は独立型と最良対照との差。差をポイントで表すには100倍する。
- `events.csv` は各長期事例の初日検出、初日の新規発報、警報の持ち越し、未検出を含む遅延を記録する。開始時点が開発期間外の事例は時間ごとの採点に含め、遅延の評価では除いた。時刻は期間の冒頭を0とした時間番号、検出時間は開始から最初の判定までを1時間とする。
- `schedule.csv` には週ごとの比較で使ったW1のrepeatと、対象の順番、入力マスク、日系列の短縮、乱数状態が一致したエポックを記載する。全部で3条件×3方式×3シード×4エポック。
