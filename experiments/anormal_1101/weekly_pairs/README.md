# W1　曜日と時刻をそろえた順位学習の再現

[追加実験の計画](PLAN.md)を実験用ブランチの `8506523` で確定した。初回実験1101-v1の開発期間までを使う。2034年は読み込まない。単一、共有、独立の各3シードで、同一条件r39の学習済みモデルを出発点に、次の4通りの学習を行う。

1. そのまま追加学習する（`repeat`）。
2. 各時間尺度で独立に逸脱の有無を分類する補助課題を加える（`local`）。
3. 同じバッチ内で相手を入れ替えて順位を学ぶ（`unmatched`）。
4. 同じ人の同じ曜日・時刻を別の週と比べて順位を学ぶ（`matched`）。

`base` は追加前のr39。統計方式には補助課題の対象となる再帰表現がないため、全ての行で同じ決定的な予測を使う。4条件の追加学習で、データを一巡するごとに新しい対を作る。バッチ内の観測順、組合せ、日系列の長さ、入力のマスク、乱数の状態をハッシュにして残す。相手を入れ替える操作は損失を求める時点でのみ使う。補助課題の96係数は推論に一切使わない。

## 推定と集計を照合する

リポジトリのルートで実行する。実験本体と同じLinux CPU、Python 3.12の環境と、開発用データ、W1の2つのZIPを使用する。文章は変換済みなので追加のモデルをダウンロードする必要はない。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
unzip -q anormal-1101-w1.zip -d "$WORK"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-w1.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.weekly_pairs.replay" "$WORK/prefix" "$WORK/w1" --jobs 2
python -m "$P.weekly_pairs.results" "$WORK/prefix" "$WORK/w1"
```

- `replay` は元の10モデルと追加した36モデルについて、推論用の共通処理で開発期間52,992人時間の確率、拠点と行動のID、確信度、上位2件の差、主観値を再生成する。保存した5配列全てで値、順序、型をバイト単位で比較する。CPUやライブラリの違いによる丸め差でも不一致となり得る。
- `results` は元の重み、校正時の選択、全試行のハッシュを確認し、学習期間の対を再構成する。学習を再実行せずに、全行を一度ずつ使ったか、相手が想定通りかを調べ、正解が異なる組を数え直す。保存済みの予測から開発成績と区間を再集計し、既存の表と一致するか確認する。採点だけでよい場合は `replay` を省略できる。

## 追加学習を再実行する

上記で用意した開発用データと初期値を使い、保存先を新しく指定する。完了した試行は検査した後で再利用する。中断した場合は、途中の重み、補助課題の係数、最適化状態、乱数状態、校正時の最良候補とログを最後に保存したエポックから読み出す。

```bash
python -m "$P.weekly_pairs.fit" "$WORK/prefix" "$WORK/refit" --jobs 2
python -m "$P.weekly_pairs.results" "$WORK/prefix" "$WORK/refit"
```

`--seeds 37` のように絞る場合も、最終的な集計には37、73、127の全てが必要。新しいZIPを作るには `results` に `--zip` で未使用の保存先を指定する。初期値も学習し直す場合は、開発用データだけを別のディレクトリに展開し、同様に `prepare` と `rhythm` を実行する。設定は `experiments/anormal_1101/recipes/r39.json`、プログラムは `trial` を使う。各ニューラル方式の3シードと統計方式の0を指定する。

## 結果の読み方

- `tables/pairing.csv` はシードと追加学習のエポックごとの表。`pairs` は全100,800組、`coincidence` は相手を替えても偶然同じ人・曜日・時刻になった組数。尺度ごとの各列は実際に順位を学べた組数。`schedule_*` は各方式の4条件が一致した場合にだけ出力する。
- `tables/seeds.csv` では `source_setting` が同じ、方式とシードも同じ行は同じ出力を指す。追加学習をした場合の `epoch` は0〜4で、0は追加前を選択した場合。`train_s` はその段階の学習時間で、`calibration_s` は校正の推論、`infer_s` は開発期間の一括推論。時間の単位は秒。
- `tables/intervals.csv` では `scope=macro`、`setting=matched-unmatched`、`contrast=independent` が中心となる差。同じ行で `contrast=independent-shared` に替えると、その差が共有型とどれほど異なるか分かる。`setting` に比較前の単独の条件名、`contrast` に `independent-best` を指定した行は、その条件で独立型を最良対照と比べた差。いずれも100倍するとポイント差となる。
- 95%区間は人物・シードを同時に復元抽出した5,000回に基づく。開発中の比較を繰り返してきた経緯は区間に含めていない。
