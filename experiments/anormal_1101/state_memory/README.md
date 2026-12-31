# M1　同じ曜日の過去の内部状態を参照する

[計画](PLAN.md)をコミット `083bafd` に保存した。初回の設定r39で学習した10モデルを用いる。単一・共有・独立の3シードずつと、曜日・時刻統計の1回に、同じ11種類の判定を適用する。LSTMでは各時間尺度の32次元の出力、統計方式では各窓の観測から求めた32次元の要約を使う。

## 配布した判定から表を再計算する

初回と同じLinux CPU環境で実行する。リポジトリ直下に移動し、初回の開発データとM1を新しいディレクトリに展開する。2034年のデータは使わない。以下のコマンドでは初回の学習済み重みも不要。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-m1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-m1.SHA256SUMS)
python -m "$P.state_memory.results" "$WORK/prefix" "$WORK/m1"
```

`results` は110通りの判定と正解から全ての表を作り直し、表がすでにあれば一致を確認する。初回のr39で保存した元の判定とスコア履歴による判定の3尺度、計60個のF1も照合する。対象は2033年7〜12月。

## 内部状態からの再計算

初回のモデルを追加で展開する。モデルZIPには他の実験条件も含むが、使うのはr39だけである。比較のための追加学習は校正用のロジスティック回帰だけで、LSTMの再学習は行わない。

```bash
unzip -q anormal-1101-v1-models.zip -d "$WORK/prefix"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-models.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.state_memory.study" "$WORK/prefix" "$WORK/m1" replay
```

初回の重みから2032年末の84日と2033年の出力を計算する。2033年の校正期間と開発期間ごとに、三つの元の確率と [r39で保存したハッシュ](r39_expected.json) を照合する。比較時刻、状態、確率、係数、閾値と全ての判定が一致していなければ停止する。浮動小数点の丸め差でも停止する場合がある。中間状態の配列は配布しない。校正の末尾84日間だけを `cache/` に保存して使い回し、開発の推論前にハッシュで確認する。

## 新しい作業先で最初から実行する場合

上の手順で入力と重みを用意し、`prepare` と `rhythm` を実行した後に次を実行する。既に初回の開発環境が整っていれば、`"$WORK/prefix"` をその作業ディレクトリで置き換えられる。

```bash
M1=$(mktemp -d)
python -m "$P.state_memory.study" "$WORK/prefix" "$M1" calibrate
python -m "$P.state_memory.study" "$WORK/prefix" "$M1" evaluate
python -m "$P.state_memory.results" "$WORK/prefix" "$M1" --zip anormal-1101-m1.zip
```

処理を再開するには同じ場所で同じコマンドを実行する。全方式の校正が終わるまで開発期間の追加判定を始めない。校正では2033年1〜3月で回帰係数と標準化に必要な値を求め、4〜6月で閾値を決める。全試行の入力、校正結果、開発判定をそれぞれ `plan.json`、`lock.json`、`estimates.json` で照合する。

## 結果の読み方

- `tables/seeds.csv` に各方式、シード、条件の成績が入る。統計方式はシード0と記す。長期事例について、最初の24時間に陽性だった割合を `found_24h`、新しい発報があった割合を `onset_24h` とした。後者には発生前から継続している陽性を含めない。
- `tables/intervals.csv` のうち `setting=weekly-state`、`scope=macro`、`contrast=independent` が中心の比較。最後を `independent-shared` にすると独立型と共有型での差の差になる。単独の条件の `independent-best` は最良対照との差である。差をポイントで表すには100倍する。
- `minus_short`、`minus_medium`、`minus_long` は、対応する層の過去との比較だけを省いた場合である。その層の現在の状態や、スコア履歴は使い続ける。
- `decisions` の圧縮ファイルは各条件につき12人、552バイト、3尺度の順とした。1バイトに8時間をまとめ、最下位ビットが最初の時刻である。
