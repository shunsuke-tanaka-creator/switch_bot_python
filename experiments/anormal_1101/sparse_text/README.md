# 1301-u1　週に1通ほど文章を共有する12人の生活を学ぶ

**学習途中で終了した。** [完了試行と再開方法](STATUS.md)を参照。以下は事前の計画と実行手順であり、選択後の成績はない。

仕事や食事の様子を伝える文章をめったに共有しない人でも、その人なりの生活の変化を見分けられるだろうか。2031〜33年の[入力と品質検査](DATA.md)では、1人当たり年平均45.0通の文が締切までに届いた。打鍵や歩数、扉、予定、過去に届いた本人の回答は引き続き利用できる。

[事前計画](PLAN.md)と[設定](plan.json)は `f37be87`、[連絡の本文](dialogues.csv)は `d0d6a9c` までに確定した。試行の条件や最終評価の指標は、ほかの参加者を使った先行実験から独立して記録する。人物、文章の共有機会、2034年の変化の現れ方を同時に変えたので、先行実験との単純な差を個々の要因の効果とは解釈できない。

## 三つの読出し

[モデル](model.py)は5分ごとの12点、1時間ごとの24点、1日ごとの28点を受け取る。各時点の隠れ状態を32次元に写す。曜日・時刻、同じ人の過去8週との比較、受信済みの情報から作る入力については[初回](../docs/protocol.md)と[日内成分の設計](../cohort/inputs.py)を参照する。季節で生活は変わるが、この比較では全ての方式で追加の年・月の位相と前年の入力を使わない。

|読出し|使う情報|末尾のみから増える学習係数|
|---|---|---:|
|original|それぞれの系列の末尾を使う|0|
|within|同じ系列の末尾から各時点の重みを決める|4,680|
|cross|ほかの2系列の末尾を平均し、各時点の重みを決める|4,680|

例えば `cross` では、最近の打鍵や直近1日の変化を手がかりに、過去28日のどこを重視するか決める。各時点の重みは時刻の古さも考慮した加法型注意機構で求める。加重平均と末尾の差を線形変換して、元の表現に足す。補正の係数はゼロで初期化する。[学習前の照合](../reports/sparse_text/preflight/README.md)では、同じ方式と同じ入力について、全ての出力が3通りで一致した。

単一LSTMには日→時→5分と引き継ぐ1組の状態、重み共有型には独立した3組の状態と共通の再帰重み、独立型には独立した3組の状態と再帰重みを持たせる。いずれにも上の3通りを適用する。曜日・時間帯別統計では本人の推定値を縮約し、ロジスティック回帰の正則化を3通り比較する。各方式に共通する観測を使い、日内の周期成分を加える場合と加えない場合をそれぞれ試す。各方式6条件ずつになる。

[実行入口](__main__.py)は、ハッシュを確認した[1201-n1の実験コード](../cohort/README.md)を作業用の一時ディレクトリに複製し、この比較に使う読出し、[文章の送信規則](dialogues.py)、[変化の強さ](intensity.py)を接続する。毎回元ファイルと[照合](parent.json)する。一時コピーでは各層の追加教師を使わない。同じシード、同じ方式の6条件で共通の初期値、訓練順、欠測マスク、日数の短縮、乱数状態を照合し、注意機構を使う4条件で追加係数の初期値も確認する。

## 全工程を完了した場合の検算手順（未実施）

[NumPyだけで検算する方法](REVIEW.md)と、保存済みのモデルで全ての出力を照合する方法がある。後者は `anormal-1301-u1-data.zip` と `anormal-1301-u1-models.zip` を1つの新規ディレクトリに展開し、[指定のCPU環境](../README.md)でリポジトリのルートから実行する。新たな文を符号化する必要はない。

```bash
set -eo pipefail
export P=experiments.anormal_1101.sparse_text
export REPLAY="$HOME/anormal-1301-u1-replay"
(cd "$REPLAY" && sha256sum --quiet -c anormal-1301-u1-data.SHA256SUMS)
(cd "$REPLAY" && sha256sum --quiet -c anormal-1301-u1-models.SHA256SUMS)
python -m "$P" "$REPLAY" prepare
python -m "$P" "$REPLAY" audit-final
python -m "$P" "$REPLAY" replay --jobs 4
python -m "$P" "$REPLAY" exercise
```

`exercise` は未回答だった合成の質問を使い、回答前の推定が変わらず、後の履歴に反映されることを検査する。手元で試すには `python -m "$P" "$REPLAY" keyboard --person 1301 --axis place` を使う。対象は `place`、`task`、`current`、`daily`。拠点と行動のIDの記録は分かれている。回答による更新は個別の辞書や履歴に保存する。実在の人の情報を入れず、端末や本番サーバーには接続しない。

## データ生成からの再実験

次の `RUN` は別の空ディレクトリにする。文章を符号化する際は、初回と同じMiniLMのローカルコピーを使う。4プロセスで分けて学習する場合は `fit --shards 4 --shard 0` から末尾の値を3まで変えて実行し、全ての完了後に `seal` に進む。再開時は同じコマンドを同じ場所で実行する。中断前のエポックと最良モデルの選択が保持される。

```bash
set -eo pipefail
export P=experiments.anormal_1101.sparse_text
export RUN="$HOME/anormal-1301-u1-new"
export ENCODER="$HOME/anormal-1101-minilm"
export CHECK="$HOME/anormal-1301-u1-checks"
python -m "$P" "$RUN" prefix --jobs 2 --encoder "$ENCODER"
python -m "$P" "$RUN" audit
python -m "$P.language" "$RUN" "$CHECK/prefix" prefix
python -m "$P" "$RUN" prepare
python -m "$P.prefix_replay" "$RUN" "$CHECK/prefix-replay.json"
python -m "$P" "$RUN" fit
python -m "$P" "$RUN" seal
python -m "$P" "$RUN" dev --jobs 4
python -m "$P" "$RUN" select
sha256sum "$RUN/selection.json"
```

開発期間の得点で4方式それぞれの条件を確定したら、選んだ条件と選ばなかった条件の全てを保存してから2034年を作る。第1経路では区間の後半ほど変化が強く、第2経路では前半ほど強くなる。両経路で同じモデル・同じ履歴を使用する。判定と正解を照合する前に、通常観測と追加欠測を合わせた308件の全予測を記録する。

```bash
python -m "$P" "$RUN" final --jobs 3 --encoder "$ENCODER"
python -m "$P" "$RUN" audit-final
python -m "$P.language" "$RUN" "$CHECK/final" final
python -m "$P" "$RUN" forecast --jobs 4
python -m "$P" "$RUN" tables
python -m "$P" "$RUN" verify
python -m "$P" "$RUN" exercise
python -m "$P" "$RUN" publish --output "$HOME/anormal-1301-u1-output"
```

評価ファイルは[1201-n1](../cohort/README.md)と共通の仕様で、`objective` は読出し方式、統計モデルでは正則化の設定を表す。時刻や学習にかかった秒数を含むファイルは、再学習のたびに照合値が変わる。

## 集計の範囲

主比較は上記の4方式・各6条件で終了する。選択前に計画した[注意機構の診断](TRACE.md)のうち、学習済みの補正を推論時に外す追加操作は実施しない。計画と検査済みのコードは記録として残し、未実施の操作から効果を主張しない。注意機構の評価には、事前に設定した末尾のみ、同じ系列からの参照、他の系列からの参照をそれぞれ学習した結果を使う。
