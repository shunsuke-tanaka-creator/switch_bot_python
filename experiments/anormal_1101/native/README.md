# S1　状態継承を学習時から使う

[実験用PR](https://github.com/shunsuke-tanaka-creator/switch_bot_python/pull/29) の `experiments/anormal_1101/native/` で実行する。[計画](PLAN.md)を追加学習前のコミット `90b3aa6` に保存した。1101-v1の開発期間だけを再利用する。追加の候補を選んで初回の最終評価をやり直す処理はない。

## 配布物を再生する

Python 3.12、Linux CPU、PyTorch 2.15.0。実験本体と同じ依存関係を使う。コマンドはクローンした `switch_bot_python` の直下で実行する。指定する2つのZIPはカレントディレクトリに置いた場合を示す。配布する `anormal-1101-v1-data.zip` からも同じ学習・開発用ファイルを取り出せる。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-s1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-s1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.native.replay" "$WORK/prefix" "$WORK/s1" --jobs 2
python -m "$P.native.results" "$WORK/prefix" "$WORK/s1"
```

配布物は学習前の r25 と追加学習後の重み、開発時の全予測、学習履歴と集計表を含む。文章のベクトルはキャッシュ済み。各人の2031年最初の時点から過去の観測を再生する。 `native.replay` は追加した18モデルと9件の継承前後の比較用出力について、確率・拠点と行動のID・確信度・上位2件の差・主観尺度が保存値とバイト単位で一致することを検査する。環境が違うと浮動小数の末尾が変わり得る。 `native.results` は元のr25を含めて保存済みの全予測を校正時の閾値で採点し、重み選択、予測からの集計、各試行の学習量を照合する。上の例では一時ディレクトリ内の集計だけを更新する。

## 追加学習を再現する

同じ `WORK` の `prefix` を使い、出力には別のディレクトリを指定する。以下の2コマンドで18試行と採点を行う。中断時は同じ指定でもう一度実行する。完了後は保存した重みを再利用し、未完了ならエポック末の重み、最良候補、オプティマイザー、学習率、乱数の状態を復元する。

```bash
python -m "$P.native.fit" "$WORK/prefix" "$WORK/refit" --jobs 2
python -m "$P.native.results" "$WORK/prefix" "$WORK/refit"
```

r25から学び直す場合には、新しい学習用ディレクトリを指定し、最初のデータZIPだけを展開する。`prepare`、`rhythm` の後で、`trial` に `experiments/anormal_1101/recipes/r25.json`、方式、シードを渡す。単一・共有・独立に対応する `single`、`shared`、`independent` はそれぞれ37、73、127。統計モデル `weekday` は0の1回。いずれも `native.fit` の前に完了させる。

## 読み方

- `s1/tables/seeds.csv` で `base` は元の窓、`switch` は推論時だけ継承、`cut` はその閾値を再校正、`window` は窓のまま追加学習、`stream` は継承して追加学習。統計方式の値を重複して記載しない。 `train_s` はその段階での学習時間、`warm_s` は開発期間より前の再生時間、`infer_s` は開発期間の推論時間。学習の並行度が異なる場合があり、システム全体の応答時間ではない。
- `any_fpr` は3尺度とも陰性の時間で1つ以上警報が出た割合の人物平均。 `long_fpr` は長期だけで判定する。 `found_24h` と `capped_h` は開発期間内に開始した長期事例で、初日の発報率と、未検出を期間末で打ち切る平均時間。期間の開始時点で進行中だった事例も、F1や偽陽性率等の時間単位の集計では除外しない。
- `s1/tables/intervals.csv` の `independent-best` は各抽出で最良の対照を選び直した差。`setting` が `stream-window` 等の行は同じ方式内の差。 `estimate`、`lo`、`hi` は0〜1尺度で、100倍するとポイント差になる。 `seed_sd` はシード間の標本標準偏差。決定的な統計方式や、各抽出で対照が変わる比較では空欄にする。
- `s1/tables/checks.json` は比較の中心とした独立型の `stream-window`、採点時間数、表のSHA-256。 `selected.pt` はS1の研究用重みで、既存アプリには読み込ませない。
