# E1　各層の予測と観測を使う検出器

[結果と解釈](RESULTS.md)に4方式の成績、予測器の誤差と照合記録を示す。

[計画](PLAN.md)をコミット `ea112d9` に保存した。実験は初回1101-v1の2031〜33年に限る。元の条件r39を含めて50試行を比較する。係数を再利用するのはr39の10試行のみ。残りの40試行は乱数で初期化し、初めから学習する。曜日時刻統計には学習中の対象区間を除いて推定する集計表を用意する。

## 何が既知か

午後6時の判定を例にすると、日系列は前日午後6時までの入力で直近の24時間を、1時間系列は当日午後2時までの入力で直近の4時間を、5分系列は午後5時半までの入力で最後の30分を推定する。訓練時に求めた本人の曜日・時刻基準は固定する。5分値の確定は1時間ごとのため、午後5時半の時点での速報には使えない。本人の回答履歴は元の融合層の後で検出器に加える。回答を予測用の出力に直接渡さない。

[予測と検出の実装](model.py)は同じ再帰重みを2度使う。追加の線形層は各方式が各系列に別々に持つため、比較対象は再帰部分の状態と重みの持ち方である。予測と観測を並べる paired と、差を明示する error で、追加する学習可能な係数はどちらも10,848個。直近の観測だけを加える direct は4,608個。検出時の入力情報と過去の主観回答は共通である。

[統計方式](statistics.py)では、時刻の区間は12人に共通とし、個別の集計表は本人ごとに推定する。訓練時の表を作るときには対象区間の前後24時間も除く。この条件を過去からの逐次予測とは解釈しない。校正と開発に用いる表は訓練期間だけから求め、更新しない。

## 保存した重みで再推論する

リポジトリのルートで、[主実験の環境](../README.md)と同じ依存関係を使う。`anormal-1101-v1-development-data.zip` に初回の学習・校正・開発用の記録と文章の数値表現がある。E1のZIPに、再使用した10試行の重み、全ての新規の重み、選択記録と開発判定を収録する。

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=experiments.anormal_1101
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-e1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-e1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.forecast_error.forecast" "$WORK/prefix" "$WORK/e1" --replay
python -m "$P.forecast_error.results" "$WORK/prefix" "$WORK/e1"
```

`--replay` は全50試行の3尺度のスコア、ID、確信度、候補間の差、主観の5配列をそれぞれバイト単位で照合する。さらに30試行で計算した、各人・各系列の予測誤差も照合する。CPU、ライブラリやスレッド数が違うと丸め誤差が生じる場合がある。元の予測での再集計だけなら再推論を省ける。

## 学習をやり直す

上記の `prepare` と `rhythm` の実行後に、別の作業先を指定する。

```bash
NEW=$(mktemp -d)
python -m "$P.forecast_error.study" "$WORK/prefix" "$NEW" calibrate
python -m "$P.forecast_error.forecast" "$WORK/prefix" "$NEW"
python -m "$P.forecast_error.results" "$WORK/prefix" "$NEW" --zip new-e1.zip
```

学習は `--seeds 37`、`--seeds 73`、`--seeds 127`、統計方式の `--seeds 0` で分けられる。分けた場合には、4組の完了後に `python -m "$P.forecast_error.study" "$WORK/prefix" "$NEW" seal` を実行する。新規の条件は全て固定してから開発期間を予測する。訓練を中断した場合は同じコマンドで最後のエポックから再開する。開発判定の保存が完了するまでは結果を集計しない。

## 数値の確認

- `tables/intervals.csv` のうち、`setting=error-paired`、`scope=macro`、`contrast=independent` が中心の比較。`contrast=independent-shared` は独立型の効果から共有型の効果を引いた値。各行の `independent-best` は最良対照との差で、復元抽出ごとに対照を選び直している。
- `tables/seeds.csv` に検出、拠点と行動、主観、パラメータ数と時間を記載する。予測の監査も推論時間に含めた。積和は入力から系列の読出しまでの行列積を対象にする。
- `tables/forecast_quality.csv` に人物・尺度別の結果を残す。偏差は観測できた項目だけで絶対誤差の平均、観測率は全項目で二乗誤差の平均を求める。偏差の推定値を0とした場合も併記する。母数は時間数と項目数の積。訓練時の補助損失で使うマスクを開発データに適用しない。
- `tables/long_events.csv` では開発期間に始まった長期の事例だけを遅延の母数に用いる。初日の陽性には発生前から続く警報を含める。初日中の新規発報は、陰性から陽性へ変わった場合に限る。
