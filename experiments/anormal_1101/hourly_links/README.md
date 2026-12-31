# T1　24個の要約を渡す接続の照合と再学習

[事前の比較条件](PLAN.md)を実験用PRのコミット `2d31871` に保存した。初回の主判定後に、修論第4章にある1時間ごとの要約を取り込む処理を調べるために行う追加実験。1101-v1の2031〜33年を使う。

## 開発期間の推定を再生する

Python 3.12、Linux CPUの環境で、実験本体の依存関係を使う。コマンドは実験用ブランチのリポジトリ直下から実行する。データには配布版の文章ベクトルを含む。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-t1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-t1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.hourly_links.replay" "$WORK/prefix" "$WORK/t1" --jobs 2
python -m "$P.hourly_links.results" "$WORK/prefix" "$WORK/t1"
```

`replay` は元のr48の10件、追加した27件、入力の長さをそろえた統計方式1件の保存済み重みを使う。各方式の開発期間全52,992人時間を再推論し、3尺度の確率、拠点・行動のID、確信度、上位2件の差、主観尺度をバイト単位で照合する。結果の再集計だけなら `replay` は省略できる。 `results` は重みと履歴、各出力、採用閾値の検査後に全スコアを再計算する。CPU等が異なる場合には丸め誤差が生じ得る。

## 学習からやり直す場合

上の `WORK` の下に新規の出力ディレクトリを指定する。再開するときも同じ指定でよい。既に完了した試行は検証の上で再利用する。途中で止まった場合は最後に記録したエポックの重み、乱数、最適化状態、学習率、最良候補と履歴から再開する。

```bash
python -m "$P.hourly_links.study" "$WORK/prefix" "$WORK/refit" --jobs 2
python -m "$P.hourly_links.results" "$WORK/prefix" "$WORK/refit"
```

`--seeds` を使うと学習を分けて実行できる。全体の集計には統計方式の0とニューラルネットワークの37、73、127がすべて必要になる。初期値のr48から学び直すにはデータZIPだけを展開した別のディレクトリを用意し、`prepare` と `rhythm` の後で `trial` に `experiments/anormal_1101/recipes/r48.json` と方式・シードを渡す。配布ZIP内の既存の実行結果と混ぜない。

## 表の対応

- `tables/seeds.csv` の各行は1つの条件・方式・シード。統計方式は12点と288点でそれぞれ決定的に1回推定する。他の列と比較するため同じ結果を記載した行は `source_setting` が同じ。計算時間を重ねて加算しない。
- `encoder_mac` は1回の評価窓に対する入力射影、再帰計算、系列の出力射影と接続の行列積の積和回数。aligned では5分系列の射影と1時間系列への変換を23回余分に計上する。要素ごとの非線形演算や入出力処理を含まない。 `train_s` はその段階の学習秒数、`infer_s` は開発期間の一括推論の秒数。
- `tables/intervals.csv` の `setting=aligned-extended` と `contrast=independent` が接続による変化。前者が同じで `contrast=independent-shared` が接続による変化の差。独立型と最良対照の差は各条件の `contrast=independent-best`。 `lo` と `hi` は個別の95%区間で、0〜1尺度の差は100倍するとポイント差になる。
