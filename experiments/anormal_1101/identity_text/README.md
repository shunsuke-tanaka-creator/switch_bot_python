# I1　回答を逐次取り込むID推定で文章の効果を調べる

[計画](PLAN.md)をコミット `c374ec8` で確定した。初回の主判定で使った22モデルについて、同じ本人の同じ軸で確認したIDを学ぶ。再生用の入力は[本人確認の実験](../confirmation/RESULTS.md)と共通である。追加する文章の特徴も、同じ時刻に計算済みの観測から取り出す。追加の正解や2034年は使わない。

## 保存した入力から学習・推定を再生する

初回と同じLinux CPU環境、リポジトリ直下で実行する。本人確認の元のファイルは `anormal-1101-v1-extras.zip` から読み込む。I1のファイルに同じ入力を重ねて保存しない。元のLSTMの再学習や文章の再変換は必要ない。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-extras.zip -d "$WORK"
unzip -q anormal-1101-i1.zip -d "$WORK"
(cd "$WORK" && sha256sum --quiet -c anormal-1101-v1-extras.SHA256SUMS)
(cd "$WORK" && sha256sum --quiet -c anormal-1101-i1.SHA256SUMS)
python -m "$P.identity_text.study" "$WORK/confirmation" "$WORK/i1" --replay
python -m "$P.identity_text.results" "$WORK/confirmation" "$WORK/i1"
```

`study` は、選ばれた22モデルの軸別の表現から各人の回帰を学び、時刻順に候補の推定と回答の反映を行う。候補ID、表示可否、表示を見送った理由、回帰で一つを強制的に選んだ場合のIDを各時刻について照合するため、全判定の並びのハッシュを記録する。同じ時刻に正しい候補と誤った候補が入れ替わった場合は、合計の件数が同じでも停止する。`results` は、初回の本人確認で報告した元の2条件を加え、全表を作り直す。

## 文章の特徴を取り出すところから実行する

初回の開発用データを追加で用意し、次を実行する。 `text.npz` では、1時間の確定文の平均ベクトル32次元と確定文の有無を、対象の人物と軸ごとに保存する。質問の時刻、回答の受信時刻、ID、入力の有無が、各モデルの過去の実験と同じ順に対応するか確認する。

```bash
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
I1=$(mktemp -d)
python -m "$P.identity_text.study" "$WORK/confirmation" "$I1" --prefix "$WORK/prefix"
python -m "$P.identity_text.results" "$WORK/confirmation" "$I1" --zip new-i1.zip
```

最初の実行で `--prefix` を使い、再開する場合は同じ作業先を指定する。元の22モデルの表現を抽出し直す場合は[追加実験の手順](../docs/development-extras.md)を参照する。既存の配備済みモデルや本番サーバーには接続しない。

## 計算と表の意味

- `readout.py` の `exclude_days` は、その日の回答の組を回帰から除いたときの予測値を、同日分の小さな連立方程式から求める。1件だけの場合はスカラーの計算になる。`PersonalIDs.observe` は回答を追加したときに、逆行列と係数を更新する。両方とも小さな入力例で、日ごとに除外したり回答ごとに学習し直したりした場合の値と照合する。
- `counts.csv` と `summary.csv` は2つの既存条件と、今回の5条件についての人数、表示の内訳、校正の成績を示す。 `people_displayed` はシードのいずれかで少なくとも1件表示できた人数。 `eligible_profiles` は人物とシードの組のうち、校正の条件を満たした数。
- `correct_rate` と `wrong_rate` は正しい表示と誤表示を表示見送りを含む全回答で割った割合。 `precision` は表示できたときに正しかった割合で、表示0件では空欄。 `direct_accuracy` は回帰の最大値を無条件に選んだ一致率であり、表示率とは異なる。 `by_text.csv` と `strata.csv` は今回の5条件について確定文の有無で分けた内訳である。
- `intervals.csv` では `axis=behavior`、`method=independent`、`policy=message`、`reference=presence` の正しい表示と誤表示が中心の比較。シードを独立した人物や回答として数えない。
