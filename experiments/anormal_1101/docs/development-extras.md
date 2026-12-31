# 2034年を使わない追加比較の再現

[確認した拠点と行動のIDを使う比較](../confirmation/RESULTS.md)と[逸脱の継続時間を使う比較 H1](../duration_filter/RESULTS.md)は、いずれも主評価の結果を確認した後の開発実験。モデルを選び直す操作は含まない。合成ID 1101〜1112の2031〜33年のデータだけで実行できる。

配布した2つのZIPを別のディレクトリに展開し、本人確認の28ファイルとH1の49ファイルが再実行で完全に一致した。[照合記録](../reports/development-extras-replay.json)

## 配布物の確認と集計

リポジトリ直下で、次の2つのZIPをカレントディレクトリに置く。データZIPに含まれる各人の2033年の `truth.npz` と `episodes.json` を使う。下記の照合は Python 3.12 と NumPy だけで実行でき、学習コードや重みの読み込みを必要としない。

```bash
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-v1-extras.zip -d "$WORK"
(cd "$WORK" && sha256sum --quiet -c anormal-1101-v1-extras.SHA256SUMS)
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
python experiments/anormal_1101/extras_audit.py "$WORK" "$WORK/prefix"
```

`extras_audit.py` は毎時の判定ビットから132行のF1、偽陽性率、長期の検出件数と遅延を計算する。本人確認は人物・シードごとの件数から集計をやり直す。5,000回の抽出を独立に再構築し、H1の256行と本人確認の264行について点推定と区間の両端を検査する。追加で、初日24時間に新しく発生した警報と、独立型の継続時間補正と元の判定との差をJSONに出力する。

## 配布した中間出力から補正と本人の確認を再生する

本体の依存関係をインストールした環境で、同じ `WORK` を使う。22モデルの推定済みの値を再利用するので、長いLSTMの学習は要らない。途中で止まった場合、計算は同じ出力先から再開できる。最後の照合結果の名前は新規に指定する。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir "$WORK/reconfirm"
cp "$WORK/confirmation/"{*.npz,manifest.json,source.json} "$WORK/reconfirm/"
python -m "$P.duration_filter.study" "$WORK/prefix" "$WORK/refit" --scores "$WORK/h1/source"
python -m "$P.confirmation.replay" "$WORK/reconfirm"
python -m "$P.confirmation.summary" "$WORK/reconfirm"
python -m "$P.development_extras" "$WORK/reconfirm" "$WORK/refit" "$WORK/verified.json" --compare "$WORK"
```

最後のコマンドは、計算した閾値・係数、時間ごとの判定、本人確認の件数と比較表を配布物とバイト単位で照合する。同じファイルを指したまま検査を通すことはできない。CPUやライブラリが異なる場合、最適化の丸め誤差で一致しない場合がある。

- `h1/source` にあるのは2033年の校正・開発の3尺度のスコア。開始・終了の率は2031〜32年の学習ラベルで計算する。1〜3月の既存の履歴回帰は元の係数を使用。期間ごとに未来を含めず、4〜6月のラベルで決めた閾値を7〜12月に適用する。
- `confirmation` には本人が確認した合成ID、対象時刻、受信時刻、直近入力の有無、元の2軸の32次元出力がある。逐次追加を使う場合も、当該回答を読む前に候補を決定する。
- 元の1101-v1の学習・校正・開発結果を全て持つ場合、`python -m "$P.duration_filter.study" "$LAB" "$HLAB"` と `python -m "$P.confirmation.inputs" "$LAB" "$FLAB"` で中間出力から作れる。各出力は元の実験と別のディレクトリに置く。後者では引き続き `confirmation.replay` と `confirmation.summary` を実行する。両方の結果が揃ったら `python -m "$P.development_extras" "$FLAB" "$HLAB" anormal-1101-v1-extras.zip` で配布物を作成できる。

## 図の再生成

作図用の `japanize-matplotlib==1.1.3` と Matplotlib を使い、リポジトリにある集計表からPNGとPDFを作成する。独立型の本人確認と継続時間の図は次の指定で再現できる。

```bash
python -m experiments.anormal_1101.extras_figures experiments/anormal_1101/reports "$WORK/figures" --only confirmation duration_filter
```
