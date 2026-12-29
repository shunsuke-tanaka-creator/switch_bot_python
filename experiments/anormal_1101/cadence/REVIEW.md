# 追試1101-k1を検算する

[実験用PR](https://github.com/shunsuke-tanaka-creator/switch_bot_python/pull/29) の `experiments/anormal_1101/cadence/` に事前計画 `PLAN.md`、生成内容の検査記録 `DATA.md`、学習・採点の実装がある。初回実験1101-v1の主判定はこの追試で変更しない。どちらも同じ12人の合成記録を使い、追試では学習期間から乱数を変えた。別の参加者への一般化を検証したことにはならない。

## 保存した判定と正解から再計算する

`anormal-1101-k1-review.zip` だけで実行できる。Python 3.12とNumPyを使用する。2026年12月の検証環境はNumPy 2.5.4。学習済みモデルや文章変換器のダウンロード、ネットワーク接続は不要。

```bash
unzip anormal-1101-k1-review.zip -d k1-review
cd k1-review
sha256sum -c anormal-1101-k1-review.SHA256SUMS
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python review/recheck.py review
```

`predictions` の `flags` に判定が入っている。配列は判定方法5種、人物12人、8時間ごとにまとめた1,095バイト、時間尺度3種の順。各バイトの最下位ビットが最初の1時間に対応する。年の初めの時点も評価に含める。正解は `corpus/1101-k1/<経路>/<人物>/truth.npz` の `y` にある。真偽値の3列は短期、中期、長期。長期の出来事は同じ場所の `episodes.json` にあり、開始を含み終端を含まない。

- 検算は学習・集計コードを読み込まない。正解と判定の積集合からF1を計算し、平常時の誤警報、長期の検出と遅れ、直前から続いていた警報も確かめる。`events.csv` の126,720行では発報開始・終了の境界と新規の警報を照合する。`adaptation.csv` の31,680行では、平常時の時間数と誤警報を日ごとに累積し直し、7日移動窓の率、適応日、未回復、評価不能を個別に確認する。いずれもシードや条件の延べ件数で、異なる被験者や出来事の数ではない。
- 各人物、各学習シード、各尺度の陽性F1を等しく重み付けする。最良対照は人物とシードを復元抽出するたびに選び直す。5,000回の標本では同じ抽出を全ての方法、条件で共有する。追試の比較対象は `test`、`changing`、`timely`、`multi` の組合せと事前に定めた。
- 3種類の学習条件、2経路、4種類の端末報告、5種類の判定で4方式を比較する。`timely` では `changing`、`all`、`active` の全入力配列が一致する場合に限り、同じ予測を参照する。反復数は増やさない。
- `evaluation/people.csv` と `seeds.csv` の11指標、`intervals.csv` の6,600行と `effects.csv` の9,504行の点推定・95%区間・該当するシード間標準偏差、`anchor.json` の判定を照合する。補助比較の区間は個別の95%区間である。
- 軽量版の検算対象は逸脱の検出。拠点・行動IDと主観状態の予測配列は大きいためハッシュを保存した。個票の回答、センサー、学習済み重みを使った再推論は次の手順で行う。

## 重みからの再推論

`anormal-1101-k1-data.zip` と `anormal-1101-k1-models-{timely,dense,varied}.zip` の計4本が必要になる。各条件の校正・開発時の予測も固定対象なので省略しない。初回実験や検算用のディレクトリとは分ける。展開先の絶対パスを `REPLAY`、検算用ZIPを展開した中の `review` までの絶対パスを `REVIEW` とする。ソースの実験用READMEに従ってCPU用PyTorchの環境を作成し、同じ版のリポジトリのルートから実行する。

```bash
P=experiments.anormal_1101
python -m "$P.cadence" "$REPLAY" evaluate --jobs 3
python -m "$P.cadence.bundles" "$REPLAY" --compare "$REVIEW"
```

`evaluate` で保管済みの正解や重みを再生成する必要はない。固定済みの文章ベクトルを読み出し、派生配列と全予測を組み立て直す。比較対象は全入力配列、440件の異なる予測について閾値適用前の確率のハッシュ、閾値、判定ビット、IDと主観値のハッシュ、時間計測を除いた集計結果。異なるCPUやライブラリで丸め方が変わるとバイト単位の照合に失敗し得る。違いを無視して結果を上書きしない。

## データの構成

データZIPの `registered.json` は追試の登録内容、`selection.json` は学習の終了後かつ最終年生成前に検証したモデル・プログラムの一覧。年ごと、人物ごとの `stream.npz` は観測値と受信時刻、`answers.npz` は表示候補と回答の原本、`truth.npz` と `episodes.json` は採点用の別ファイル。端末報告と質問の制約は観測を読み出す際に適用する。2031、2032、2033年の後に2034年の `test` と `replication` が分岐する。`checks` には品質検査、`vectors` には確定文のベクトルがある。データの解釈はリポジトリの `docs/dataset.md` と `cadence/PLAN.md` も参照する。

配布物を作り直す場合は、全ての採点が完了した実験領域を `KLAB` とし、別の保存先を指定して `python -m "$P.cadence.bundles" "$KLAB" "$OUTPUT"` を実行する。ZIP内のファイルとチェックサムを照合し、既存の別内容のZIPは上書きしない。

## 全条件を画面で比較する

検算用ZIPを展開したディレクトリに `panel.py` と `panel.html.in` がある。NumPyだけで毎時の判定から検算し、120条件、4方式、12人の数値を1つのHTMLファイルにまとめられる。既に生成済みの `anormal-1101-k1.html` も同じもの。ファイルをブラウザで開くと、報告頻度や判定方法を変えながら、評価値、区間、人物差を確認できる。ネットワークやモデルは不要。

```bash
python k1-review/review/panel.py k1-review/review anormal-1101-k1.html
```

画面上部には追試の事前指定条件を常に表示し、ほかの組合せの結果は下の表で確認する。表の数値を選ぶと対応する学習・送信条件に移動する。CSV保存では、表示中の条件に限らず全6,600行の区間推定または全9,504行の比較結果を出力する。数値は元の単位のまま、F1や割合の差は100倍するとポイント差になる。

## 論文用の表と図を作る

リポジトリ直下で、検算用ZIPの展開先を指定する。図を作るときは `experiments/anormal_1101/requirements-figures.txt` の依存関係を使用する。

```bash
python -m experiments.anormal_1101.cadence.publication k1-review/review k1-tables --figures k1-figures
```

`coverage_totals.csv` は質問の機会、回答の数、送信と採用の数を12人で合計したもの。`additional_outputs.csv` では、IDと主観状態の集計をシードで平均する。同じ出力を使う5通りの逸脱判定でIDや主観状態を別々に学習したとはみなさない。習慣の定着から誤警報率が落ち着くまでの日数は、評価できる人を分母に、回復した人での平均と、28日打ち切りでの平均を分けた。初週や第4週に平常時がなければ、その期間の率は欠測とした。
