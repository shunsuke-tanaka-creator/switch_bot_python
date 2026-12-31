# R1　回答が届く前後の判定を再現する

[事前に定めた条件](PLAN.md)をコミット `fef407c` に保存した。1101-v1で主比較に選んだ22モデルと、設定をr39にそろえた10モデルを使う。共通する3モデルは一度だけ読み出し、全29モデル分の結果を保存する。主観状態や拠点・行動の推定が済んだ後、**本人の回答が届いた次の判定**から、その人の該当項目の記憶を更新する。

## 判定からの検算

リポジトリ直下で、初回と同じLinux CPU、Python 3.12、NumPy、SciPy、PyTorchの環境を使う。新しい作業先に初回の開発用データとR1のZIPを展開する。再学習、文章の変換、実機やサーバーへの送信は不要。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-r1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-r1.SHA256SUMS)
python -m "$P.response_updates.results" "$WORK/prefix" "$WORK/r1"
```

`results` は2033年7〜12月の質問時刻と到着時刻、項目別の有効回答を再処理し、保存された各時点の判定と正解から全ての表を作り直す。既に表がある場合は一致を確認する。初回のr39で取得した元の判定とスコア履歴による判定について、4方式10試行の3尺度、計60個のF1とも照合する。

### 重みから推論し直す場合

上記に加えて初回のモデルZIPを使う。準備と履歴の計算後、追加判定に必要な全ての予測を作り直す。初回のモデルZIPには他の実験条件も含まれるが、再生に使うのは採用した各方式とr39の重みである。最終年の原本は不要。

```bash
unzip -q anormal-1101-v1-models.zip -d "$WORK/prefix"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-models.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.response_updates.study" "$WORK/prefix" "$WORK/r1" replay
```

`replay` は2033年の校正と開発の期間で、3尺度の確率、ID、確信度、次点との差、主観尺度の値の型・形状・ハッシュを照合する。数値最適化と閾値の選択もやり直し、追加の係数と判定の一致を検査する。丸め差でも不一致になることがある。検算の作業領域を元の実験に上書きしない。

## 初回の学習結果を使う場合

初回実験を直接学習した場所に `runs/<設定>/<方式>/s<シード>/{cal,dev}.npz` がある場合は、保存した予測を使える。次は初回の作業ディレクトリを `LAB` とし、R1の出力先を `R1` に指定する。モデルZIPだけを展開した作業領域では `replay` を使う。

```bash
R1=$(mktemp -d)
python -m "$P.response_updates.study" "$LAB" "$R1" calibrate
python -m "$P.response_updates.study" "$LAB" "$R1" evaluate
python -m "$P.response_updates.results" "$LAB" "$R1" --zip anormal-1101-r1.zip
```

校正を途中から再開するには、同じ場所と同じコマンドを使う。全29試行がそろうまで、開発期間の追加判定は実行しない。各段階の入力、処理、ファイルは `plan.json`、`lock.json`、`estimates.json` で照合する。1〜3月の校正回帰、4〜6月の閾値、7〜12月の開発判定は時間順に分ける。

## 配布した表

- `tables/seeds.csv` の `selected` は主比較で選んだ条件、`common` は同じr39の設定のときに1。独立型の37、73、127は両方で1になる。両方の結果を合算しない。
- `tables/intervals.csv` のうち `panel=selected`、`scope=macro`、`setting=both-answer`、`contrast=independent` が中心の結果。最後を `independent-shared` にすると同じ効果を独立型と共有型で比べた差。単独の条件で `independent-best` は独立型と最良対照の差を表す。差をポイントで表示する場合は100倍する。
- `tables/by_receipt.csv` は直近の有効回答を使えるようになってから0〜5時間、6〜23時間、その他の区分を、それぞれ `first_six`、`through_day`、`older` で表す。いずれも元の到着列で分け、1週間遅らせる判定でも区分を変えない。回答が一度も届いていない時間もその他に含む。
- `predictions` の圧縮ファイルには、各判定方法について人物12人、552バイト、3尺度の順で判定が入る。1バイトに8時間をまとめ、最下位ビットが最初の時刻である。
- 元の検出器で既に行っていた回答履歴の利用は、全ての比較で維持する。追加処理だけの差を調べるための1週の遅延を、アプリ全体で受信を遅らせた場合と解釈しない。
