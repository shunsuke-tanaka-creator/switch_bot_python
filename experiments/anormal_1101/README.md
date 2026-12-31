# 本人の普段の生活からの逸脱を検出する三階層LSTM

**研究用に勧めるのは [1201-n1の独立型](cohort/RESULTS.md)（`clock / original`）。** 本人の過去8週の同じ曜日・時刻との差を取り、日内の活動時刻を残す。5分・1時間・1日の3系列を別々に読み、各末尾の状態を統合する。短期・中期の成績と計算量を考慮した選択で、**最良対照を5ポイント上回る目標は未達**。重みを別々に持つ効果より、個人の基準と複数の時間幅を残す効果に強い根拠がある。

[全実験の結果・採用理由と限界](docs/experiments.md) ／ [修論用の本文と図表](docs/manuscript-summary.md) ／ [1301-u1の保存状況](sparse_text/STATUS.md)

## 最終評価を終えた3実験

|実験|単一|共有|独立|統計|最良対照|差（ポイント）|差の95%区間|
|---|---:|---:|---:|---:|---|---:|---:|
|1101-v1|0.6184|0.6163|0.6312|0.5399|単一|+1.28|［−0.09，+2.18］|
|1101-k1|0.5617|0.5626|0.5599|0.4001|共有|−0.26|［−1.11，+0.32］|
|1201-n1|0.6416|0.6408|0.6442|0.5414|単一|+0.26|［−0.73，+0.95］|

各行は事前に決めた第1経路のMacro-F1。差は独立型から最良対照を引き、丸める前に100倍した。3実験とも差の95%区間は0を含む。1101-k1の人物設定は初回と同じで、最終評価済みの人物は計24人。1301-u1では学習途中の値を主比較に使わず、36人をまとめた副次解析も行っていない。

![初回と追試の主判定と別経路。独立型と最良対照の差と95%区間](reports/figures/three-studies.png)

端末の報告頻度が変わるときは、学習時にも同じ変動を想定する。1101-k1では独立型で0.4497から0.6190に改善した。単一型と共有型でも改善した。1201-n1でこの学習法を併用した効果は測っていない。

## 初回1101-v1の設計

ある人の普段の生活に照らして、いつもと異なる時間が続いているかを調べる。文中の *anormal* はこの意味で使う。架空の12人に対し、入力直後の1〜3時間、外出経路や日中の過ごし方が変わる4〜12時間、移動量や生活時間が変わる15〜26日を別々に判定する。複数の時間尺度で同時に変化が起きることもある。

[全実験の結果と限界を読む](docs/experiments.md) ／ [端末の送信頻度の追試](cadence/RESULTS.md) ／ [別の12人による追試](cohort/RESULTS.md) ／ [文章の共有が少ない12人の比較](sparse_text/README.md)

## 初回の最終評価の結果

**三階層・独立型のMacro-F1は0.6312で、最良対照の単一LSTMとの差は+1.28ポイントだった。目標の+5ポイントには届かなかった。** 人物とシードを対応させて5,000回復元抽出し、最良の対照を各回で選び直した差の95%区間は−0.09〜+2.18ポイント。差が0の可能性も残る。2034年の本条件105,120人時間だけで判定した。

|方式|条件|Macro-F1|短期F1|中期F1|長期F1|平常時の偽陽性率|
|---|---|---:|---:|---:|---:|---:|
|単一LSTM|r40|0.6184|0.6892|0.5663|0.5996|15.18%|
|三階層・再帰重み共有|r47|0.6163|0.6930|0.5608|0.5952|14.74%|
|三階層・再帰重み独立|r39|**0.6312**|**0.6995**|**0.5727**|**0.6215**|**13.00%**|
|曜日・時刻統計|r24|0.5399|0.6034|0.4618|0.5544|19.77%|

[結果と考察](docs/results.md) ／ [修論用の本文・図表と組版手順](docs/manuscript.md) ／ [追試の節](docs/manuscript-k1.md) ／ [主な数表](reports/evaluation/results-1101.md) ／ [全試行](reports/development/fits.csv) ／ [再推論の照合結果](reports/replay-verification.json) ／ [再現方法](#小規模な検査と開発側の再現)

![本条件・別シナリオ・欠測条件について、最良対照との差の95%区間と5ポイントの目標を示す](reports/figures/case-differences.png)

独立型は長期のF1が4方式で最も高かった。一方、長期の変化を最初の24時間以内に検出できた割合は独立型27.08%、単一型39.29%だった。警報を出した時間の合計と、変化の初期に検出できるかどうかは、分けて評価する必要がある。

## 条件を選んだ過程

**開発比較 r00〜r49**　2033年後半の52,992人時間で50条件・500試行を比較した。各方式の開発Macro-F1が最も高い設定で、独立型と最良対照の単一型との差は+1.13ポイント。95%区間は−0.96〜+2.11ポイントで、目標の+5ポイントには届いていない。開発成績を基に[選択した条件と検証内容](plan.json)を固定した。[主比較の設定、重み、閾値](reports/selection.json)を保存した後に、2034年の本条件と別シナリオを生成した。開発結果と最終結果は合算していない。

| 方式 | 採用条件 | 開発Macro-F1 | 短期F1 | 中期F1 | 長期F1 |
|---|---|---:|---:|---:|---:|
| 単一LSTM | r40 | 0.6729 | 0.6835 | 0.6662 | 0.6690 |
| 三階層・再帰重み共有 | r47 | 0.6713 | 0.6827 | 0.6695 | 0.6617 |
| 三階層・再帰重み独立 | r39 | 0.6842 | 0.6886 | 0.6698 | 0.6942 |
| 曜日・時刻統計 | r24 | 0.5721 | 0.5922 | 0.5350 | 0.5892 |

[全50条件のMacro-F1と区間](reports/development/r00-r49.md) ／ [仮説・未達の結果と改善過程](docs/development.md) ／ [文献情報](docs/related.bib)

<details>
<summary>各条件での4方式の精度と対照との差</summary>

左に開発Macro-F1、右に同一条件の独立型と最良対照との差と95%区間を示す。統計方式の設定も各行に対応する。各方式が別々に選んだ条件の比較は上表を参照。

![r00〜r14、個人偏差の導入と容量配分](reports/figures/development-1.png)
![r15〜r29、系列の長さと履歴の扱い](reports/figures/development-2.png)
![r30〜r44、時間による集計と参照期間](reports/figures/development-3.png)
![r45〜r49、各階層の組合せと学習上限](reports/figures/development-4.png)

[日系列の設計と長期の検出精度・誤検出率](reports/development/time-scales.md) ／ [全条件の数値](reports/development/conditions.csv) ／ [各条件の区間](reports/development/development_intervals.csv) ／ [採用条件の区間](reports/development/winners.csv)

</details>

## 追試と追加の検討

以下の試行は最初の4方式の比較を終えてから行った。初回の主判定に加えず、独立した目的ごとに結果を分ける。

|調べる点|データと比較|
|---|---|
|[文章を週に1通ほど共有する場合](sparse_text/README.md)|追試1301-u1。学習の途中で終了。最終年は未生成|
|[別の12人で時間と変化を学ぶ](cohort/RESULTS.md)|追試1201-n1。独立型0.6442、単一型との差+0.26ポイント。時刻情報で再帰3方式とも改善し、変化を学ぶ補助課題の効果は確認できなかった|
|[端末の報告頻度と日数別の判定](cadence/RESULTS.md)|追試1101-k1。事前指定条件で独立型0.5599、最良対照との差−0.26ポイント。学習時に送信頻度を変えると全方式で改善した|
|[状態の継承](native/RESULTS.md)|初回の開発期間。5分、1時間、1日ごとの記憶をそのまま次の区間に渡して学習する|
|[階層間の接続先](hourly_links/RESULTS.md)|初回の開発期間。末尾だけに比べて各時刻へ渡したときの効果は独立型で−0.06ポイント|
|[同じ人の同じ曜日・時刻での比較](weekly_pairs/RESULTS.md)|初回の開発期間。比較相手を入れ替えた場合と比べ、独立型で−0.19ポイント。差は1シードだけで生じた|
|[継続時間を用いた判定](duration_filter/RESULTS.md)|初回の開発期間。誤報と、変化の初日に気づける割合の両方を調べる|
|[本人の回答とIDの候補](confirmation/RESULTS.md)|初回の開発期間。表示の見送り、正しい候補、誤った候補を区別する|
|[文章の再出現と本人の表現の変化](message_content/RESULTS.md)|初回の開発期間。本人が同じ時刻に書く内容との差を使うと独立型で−0.46ポイント。文章を除くと行動一致率が下がった|
|[行動・拠点の表示と入力文の内容](identity_text/RESULTS.md)|初回の開発期間。文の有無と内容を分け、表示の正誤を人物ごとに調べる。|
|[質問時の推定と本人の回答のずれ](response_updates/RESULTS.md)|初回の開発期間。回答の内容にずれを加えたとき、独立型は−0.61ポイント|
|[過去の同じ曜日・時刻の状態との比較](state_memory/RESULTS.md)|初回の開発期間。過去8週との比較を加えると独立型で−0.26ポイント。長期の初日検出と誤報がともに増えた|
|[ゲートごとの重み共有](gate_sharing/RESULTS.md)|初回の開発期間。忘却だけを独立にした場合と候補値だけを独立にした場合の差は+0.005ポイント。学習できる係数の数をそろえた全27比較で区間が0を含んだ|
|[一日の中で変化した時刻](clock_shape/RESULTS.md)|初回の開発期間。午前0時を基準にした効果は独立型で+0.61ポイント。平常時の誤報が減り、長期の遅延が延びた|
|[予測した生活と観測の差](forecast_error/RESULTS.md)|初回の開発期間。予測値と観測値を並べる場合に比べ、差を明示すると独立型で−0.75ポイント。長期のF1が下がった|
|[誤警報を制限した個人別の判定](alert_budget/RESULTS.md)|初回の校正期間で上限を設け、次の半年の誤報と遅延を比べる|

[継続時間と本人確認の再現手順](docs/development-extras.md)

## どこに何があるか

- [事前計画](docs/protocol.md)と[固定値](protocol.json)に、期間、乱数、判定基準、信頼区間の計算方法を定めた。主要指標は各人の短期・中期・長期に対する陽性F1の等重み平均。最良の対照は比較のたびに選び直す。
- [データの設計と項目](docs/dataset.md)、[日本語の点検](docs/wording.md)、[生成規則のハッシュ](docs/generator-lock.json)、[開発側の検査結果](reports/prefix)、[2034年の検査結果](reports/final)を公開する。合成した正解は観測ファイルから分離する。
- [修論第4章との対応と先行研究](docs/position.md)で、推定課題での共有と時間尺度間での重みの共有を区別した。
- [キーボード側の実装と入力の照合](docs/keyboard.md)では、端末の操作とモデルの98次元を照らし合わせた。合成例を[受信項目別のJSON Lines](client_view.py)に展開できる。[質問の表示上限と記録状態の報告頻度を変える検証](docs/client-sensitivity.md)と[学習時から同じ制約を適用する検証](docs/client-aligned.md)を別に定めた。
- [採用した独立型の計算手順と損失関数](docs/selected-model.md)、[モデルとキーボードの関係](docs/implementation.md)、[LSTM](network.py)、[統計モデル](weekday.py)、[観測の集計](rhythm.py)、[条件別の設定](recipes)を参照できる。
- [時系列の閲覧と検算](docs/review.md)では、日ごと・時間ごとの4方式の判定に加え、人物別の誤検出・見逃しを調べられる。開発用の図は r17 の完了後に `python -m "$P.timeline" "$LAB" "$LAB/r17.html" --pilot` で作成できる。
- [同じ条件で学習し直す検査](docs/review.md#採用条件を初めから学習し直す)では各方式1試行ずつ、[モデルファイル、校正・開発の全予測と指標](reports/development/retrain-audit.json)が一致した。独立型では第6エポック終了後に別プロセスで再開した。[エポックごとの記録](reports/development/retrain-epochs.csv)も保存した。
- [学習](trial.py)、[全試行の台帳](ledger.py)、[モデルの固定](freeze.py)、[最終予測の保存](inference.py)、[採点](scoring.py)を分けた。最良の条件だけを保存すると、試した回数や改善しなかった条件が分からなくなるためである。

本ディレクトリは実験専用。既存の研究アプリのデータベース、配備したモデルおよび旧実験の保存先への書き込みは行わない。初回1101-v1と報告頻度の追試1101-k1は合成ID 1101〜1112、[新しい人物の追試1201-n1](cohort/README.md)は合成ID 1201〜1212を扱う。旧ID 1002のログそのものを学習に用いない。実データや実在者の回答は持ち込まない。

## 配布データからの再推論

配布用のデータとモデルを空のディレクトリに展開し、両方のZIPで全ファイルのSHA-256を照合した。確定文のベクトルと学習済みの重みから再開し、観測配列を作り直して再推論した。閾値を適用する前のスコアを含む**全441件の予測ファイル**が[元の記録](reports/replay.json)とバイト単位で一致した。評価ファイル43件は、実行時間を記録する3表の各3列を除いて一致した。条件別の同時区間を含む4つのCSVも再計算して照合した。

[照合結果とZIPのハッシュ](reports/replay-verification.json)に、対象、除外列、検証用のコマンドを記録した。ディスクを節約するため、再構築して一致を確認した大きな配列や予測ファイルは、その確認後に同じ実体を参照するようにした。学習からやり直す検査は別に[各方式1件ずつ](reports/development/retrain-audit.json)で行った。

## 小規模な検査と開発側の再現

リポジトリのルートから実行する。検証環境は Linux、Python 3.12、CPU版PyTorch。学習は各プロセス内1スレッドに固定する。生成物はリポジトリ外の空の実験領域を指定する。中断からの再開は同じ領域を指定する。

```bash
python3.12 -m venv .venv-lab
source .venv-lab/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python -m pip install -r requirements-test-linux-cpu.lock.txt -r requirements-dev.txt -r requirements-ml.txt
export P=experiments.anormal_1101
export A=experiments/anormal_1101
export LAB="$HOME/anormal-1101-v1"
export ENCODER="$HOME/anormal-1101-minilm"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q "$A/tests"
```

文章の符号化には本体と同じ `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`、リビジョン `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` を用いる。初回だけ公開モデルの取得が必要で、既存の同じローカルモデルがあればそのディレクトリを指定する。確定文ごとの32次元のベクトルをキャッシュし、4方式で共用する。

```bash
if [ ! -d "$ENCODER" ]; then python -m research.text_setup --output "$ENCODER"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python -m "$P.reproduce" "$LAB" prefix --encoder "$ENCODER" --jobs 4
python -m "$P.signals" "$LAB"
python -m "$P.span" "$LAB"
```

最初に条件 `r00` の4方式を試す場合は次のように実行する。条件ごとにデータ、設定、重みを照合してから既存の試行を再利用する。別の設定を使う場合は別名で保存する。プロセス数はメモリに応じて減らせる。

```bash
python -m "$P.sweep" "$LAB" r00 --seeds 37 73 127 --jobs 4
python -m "$P.diagnose" "$LAB" r00
python -m "$P.gaps" "$LAB" r00 independent 37
python -m "$P.memory" "$LAB" r00 --seeds 37 73 127
python -m "$P.gradient" "$LAB" r00
python -m "$P.preflight" "$LAB" --variants r00
python -m "$P.ledger" "$LAB"
```

## 1人分の入力と回答を日ごとに確認する

`daybook` は生成済みの合成ログを読む。入力セッション、センサー、回答の発生・受信日時を日本時間で出力する。正解を同時に確認したい場合だけ `--include-truth` を指定すると、別のファイルに時点ごとの判定対象と拠点・行動IDを出力する。新しい出力先を指定する。

```bash
python -m "$P.daybook" "$LAB" 1101 2033-07-01 "$LAB/sample-day" --include-truth
python -m "$P.release" "$LAB" "$LAB/distribution" --development-data
```

2行目は学習・校正・開発に使用した2031〜33年のデータのみをZIPにまとめる。開発版にも全データ版にもモデル学習用の環境がなくてもログを確認できる[読出し手順](docs/READ-DATA.md)と `reference.daybook` を含める。2034年は全データ版に限り、`--scenario test` または `--scenario replication` を明示する。

## 50条件の学習と中断後の再開

以下は全比較の手順。上の小規模な検査で使った領域でもそのまま続けられる。途中から再開する場合は、以前の学習プロセスが終了済みか確認し、同じ `LAB` と保存済みの入力を使う。

```bash
python -m "$P.planning" "$LAB" status
python -m "$P.planning" "$LAB" develop --jobs 4
python -m "$P.planning" "$LAB" plan
python -m "$P.development_report" "$LAB" "$LAB/selection-audit"
python -m "$P.planning" "$LAB" extra --jobs 4
python -m "$P.development_report" "$LAB" "$LAB/development-contrasts" --ablations
```

- `status` は開発500試行を確認し、完了数と残数を表示する。完了済みの試行は入力版、条件名、方式、シード、重みのハッシュを照合する。
- `develop` は未完了の試行のみを実行する。ニューラル方式は保存済みの重み、最適化器、学習率のスケジュール、乱数状態から再開する。
- `plan` は全条件の完了後に各方式の開発平均を比較し、選んだ独立型から各要素を外す条件と、長期入力と構造の効果を分ける比較を作る。`plan.json` と追加の条件ファイルはこの実験用ディレクトリだけに作成する。異なる既存の計画や設定を上書きしない。
- `development_report` は開発期の混同行列を読み直し、全試行で人数、時間数、陽性数が一致することを検査する。採用条件ごとの成績、同じ条件番号での比較、選択時に1人ずつ除いたときの成績を出力する。
- `extra` は同じ計画を再確認して、最終評価用の追加シードと、未学習の補助比較を実行する。開発データの校正結果と、読み直したモデルによる推論を照合する。続く `--ablations` では[開発期間の116比較](reports/development/ablations/contrasts.csv)と入力・構造による差の差を別途出力する。

## 最終評価と検算

設定、重み、閾値、解析手順を固定してから初めて2034年の2経路を生成する。手順を分けて、評価に使うモデルが確定した時点の `selection.json` を保存する。2経路は同じ過去を共有するため、主比較には本条件だけを用いる。

```bash
python -m "$P.reproduce" "$LAB" seal
python -m "$P.reproduce" "$LAB" evaluate --encoder "$ENCODER" --jobs 4
python -m "$P.tables" "$LAB" "$LAB/tables"
python -m "$P.paper_tables" "$LAB/tables" "$LAB/manuscript"
python -m pip install -r "$A/requirements-figures.txt"
python -m "$P.figures" "$LAB/tables" "$LAB/graphics" --plan "$A/plan.json"
python -m "$P.condition_bands" "$LAB" "$LAB/condition-bands"
python -m "$P.replay_audit" "$LAB" --record "$LAB/replay-reference.json"
python -m "$P.release" "$LAB" "$LAB/distribution" --figures "$LAB/graphics"
```

`tables`、`paper_tables`、`condition_bands`、`release` は新しい出力先を指定する。`condition_bands` は[条件別の差についての同時区間](docs/condition-bands.md)を別に計算する。`paper_tables` は主判定、最終評価の対象時間数、各方式のシード数、検算済みの差と区間を照合してから、修論用の5表をMarkdownとLaTeXに出力する。配布した重みから再推論するときは、データとモデルのZIPを同じ空のディレクトリに展開する。モデルZIPには元の予測と集計結果の照合用に `replay-reference.json` を含める。以下では展開したディレクトリを `REPLAY` とする。再推論は当該版のリポジトリのルートで実行し、`research/` の実装も同じ版を使う。文章ベクトルを再利用するため、エンコーダーのダウンロードは不要。軽量な主比較の検算には [review.md](docs/review.md) を参照する。

```bash
python -m "$P.reproduce" "$REPLAY" replay --jobs 3
python -m "$P.replay_audit" "$REPLAY" --compare "$REPLAY/replay-reference.json"
```

## 予測確率を平均する場合の補助評価

主比較の各シードの推定を維持したまま、[出力の平滑化、変化の強調、確率のモデル間平均](docs/decision.md)を別に評価する。`seal` は主比較の採用条件が確定してから、校正区間で決めた補助判定の閾値を `decision-policy.json` に保存する。最終年を生成した後にこのファイルを作り直すことはできない。`evaluate` と `replay` ではこの記録がある場合、主比較の採点に続き `decision/` に補助評価を保存する。元の判断を使った全4条件の点推定と95%区間が主比較と一致することも検査する。予備実験はr17の開発試行がそろった環境で一度だけ `python -m "$P.decision" "$LAB" pilot` を実行する。

### 予測値の履歴による補正

[補正手順](docs/score-history.md)では、別々の四半期で回帰係数と閾値を学習し、過去の推定値の利用と現在の出力の変換を切り分ける。r39 の開発確認には `python -m "$P.score_history" "$LAB" pilot` を使う。`seal` では、主比較の選択を固定した後に全方式の係数と閾値を `score-history.json` に保存する。`evaluate` と `replay` は、記録済みの予測ファイルから補正後の結果を `score-history/test/` に書き出す。主比較の判定と補正前の行が一致することも検査する。

### 誰の生活を基準にするか

r39 の学習済みモデルを固定し、本人の曜日・時刻別の平均を、本人の時刻別の平均や他の架空人物の曜日・時刻別の平均と差し替える。[操作する入力と制約](docs/personal-reference.md)を記録した。`python -m "$P.personal_reference" "$LAB" dev` は開発用。`seal` までに開発側の結果を、`evaluate` と `replay` で最終評価の結果を `personal-reference/` に保存する。配布モデルからの再推論では開発用の再計算は不要。

[水準と曜日・時刻による変動を分けた場合](docs/reference-components.md)についても `reference-components/` に保存する。開発では上記の検査の後、`python -m "$P.reference_components" "$LAB" dev` で確認できる。どちらも、入力の一部を推論時だけ変える検査である。

## 本人確認の再生

[選んだ独立型での動作検査](docs/implementation.md#キーボードでの再生実験)は一時領域で再現できる。同じ人物で後の時間に進めると、過去に確認した拠点・行動がそれぞれのマップに反映される。空欄で見送りも可能。主観回答は受信後の推定から履歴に加える。再生用の追記は実験領域の `replay` 以下に保存し、比較結果に混ぜない。

```bash
RUN="$LAB/runs/r39/independent/s37"
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis place
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis task
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis current
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis daily
```

## 解釈上の範囲

介入前から観測できた本人の生活に対する変化を学習する。学習には合成した介入の教師を用いる。現実の利用者から同じ教師が得られるとは限らない。再現条件でも同じ人の過去と生成器を共有するため、新しい人物や実データに対する有効性、医学的な意味、個別の介入が必要かどうかまでは判断できない。
