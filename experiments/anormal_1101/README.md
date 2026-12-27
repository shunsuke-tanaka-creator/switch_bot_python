# 本人の普段の生活からの逸脱を検出する実験 1101-v1

ある人の普段の生活に照らして、いつもと異なる時間が続いているかを調べる。文中の *anormal* はこの意味で使う。架空の12人に対し、入力直後の1〜3時間、外出経路や日中の過ごし方が変わる4〜12時間、移動量や生活時間が変わる15〜26日を別々に判定する。複数の時間尺度で同時に変化が起きることもある。

**開発中の比較　r00〜r24**　2033年後半の独立型の最高Macro-F1は0.6732（r17）、最良対照は単一LSTMの0.6671（r17）だった。差は+0.61ポイント（人物とシードを対応させた95%区間−1.37〜+1.65）で、5ポイントには届いていない。図の右はそれぞれの設定の中だけで比較した差。設定を選んだ後の独立した評価とは区別する。

![r15〜r24の開発比較](reports/figures/development-2.png)

<details>
<summary>初期条件から r14 までの結果</summary>

![r00〜r14の開発比較](reports/figures/development-1.png)

</details>

[条件別の数値](reports/development/conditions.csv) ／ [95%区間](reports/development/development_intervals.csv) ／ [設計の変遷と採否](docs/development.md)

最終年と再現条件は重み、閾値、設定と解析仕様の固定後に生成する。

## どこに何があるか

- [事前計画](docs/protocol.md)と[固定値](protocol.json)に、期間、乱数、判定基準、信頼区間の計算方法を定めた。主要指標は各人の短期・中期・長期に対する陽性F1の等重み平均。最良の対照は比較のたびに選び直す。
- [データの設計と項目](docs/dataset.md)、[日本語の点検](docs/wording.md)、[生成規則のハッシュ](docs/generator-lock.json)、[開発側の検査結果](reports/prefix)を公開する。合成した正解は観測ファイルから分離する。
- [修論第4章との対応と先行研究](docs/position.md)で、推定課題での共有と時間尺度間での重みの共有を区別した。
- [モデルとキーボードの関係](docs/implementation.md)、[LSTM](network.py)、[統計モデル](weekday.py)、[観測の集計](rhythm.py)、[条件別の設定](recipes)を参照できる。
- [学習](trial.py)、[全試行の台帳](ledger.py)、[モデルの固定](freeze.py)、[最終予測の保存](inference.py)、[採点](scoring.py)を分けた。最良の条件だけを保存すると、試した回数や改善しなかった条件が分からなくなるためである。

本ディレクトリは実験専用。既存の研究アプリのデータベース、配備したモデルおよび旧実験の保存先への書き込みは行わない。合成ID 1101〜1112だけを扱う。旧ID 1002のログそのものを学習に用いない。実データや実在者の回答は持ち込まない。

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
python -m "$P.generate" "$LAB" --jobs 3
python -m "$P.quality" "$LAB"
python -m "$P.audit" "$LAB"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m "$P.encode" "$LAB" "$ENCODER"
python -m "$P.prepare" "$LAB"
python -m "$P.contract" "$LAB"
python -m "$P.rhythm" "$LAB"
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

## 本人確認の再生

同じ人物で後の時間に進めると、過去に確認した拠点・行動がそれぞれのマップに反映される。空欄で見送りも可能。主観回答は受信後の推定から履歴に加える。再生用の追記は実験領域の `replay` 以下に保存し、比較結果に混ぜない。

```bash
RUN="$LAB/runs/r00/independent/s37"
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis place
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis task
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis current
python -m "$P.keyboard" "$LAB" "$RUN" --person 1101 --axis daily
```

## 解釈上の範囲

介入前から観測できた本人の生活に対する変化を学習する。学習には合成した介入の教師を用いる。現実の利用者から同じ教師が得られるとは限らない。再現条件でも同じ人の過去と生成器を共有するため、新しい人物や実データに対する有効性、医学的な意味、個別の介入が必要かどうかまでは判断できない。
