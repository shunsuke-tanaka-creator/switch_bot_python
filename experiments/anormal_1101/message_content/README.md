# J1　入力文の内容を変換する比較

[結果と解釈](RESULTS.md)に4方式の成績、開発期間の文の再出現別の比較と照合記録を示す。

[事前計画](PLAN.md)をコミット `cfc4218` で固定し、[入力の照合](../reports/message_content/manifest.json)を `fc39c8f`、学習と選択の手順を `f2d3f2f` に保存した。初回の生活記録、本人回答、文面や時刻は変更していない。

## どんな文が再び現れたか

元の3年間に含まれる確定文102,045件のうち、判定の締切までに届いたものは96,125件で、異なる文は54,863件。元の特徴量は受信時刻を考慮している。入力時に端末で確定した文と、サーバーが判定に利用できた文の数は異なる。

|区分|全ての人時間|締切までに届いた文|異なる文|本人が以前に使用|他の人だけが使用|訓練期には未出|
|---|---:|---:|---:|---:|---:|---:|
|2031〜32年|210,528|64,093|40,686|—|—|—|
|2033年上半期|52,128|15,768|12,933|5,148|3,325|7,295|
|2033年下半期|52,992|16,264|13,540|5,099|3,399|7,766|

既出かどうかの基準は最初の28日を含む2031〜32年の全文である。翌年の文はこの集合に追加しない。「他の人だけが使用」は、本人の訓練期には未出で、他の人の訓練期にはある場合を指す。日付、場面、意味が似ていても文面が一字でも異なれば別の文として数えた。比較に使う集合そのものの行に再出現の割合は記載しない。

[人物別の内訳](../reports/message_content/recurrence.csv)では、訓練期間の行は全て自分自身の集合と照合した値となる。今回の合成ログでは、判定に利用できた確定文は1人1時間当たり最大1件だった。複数の種類の文が混ざる時間は0件である。現実に短時間で何度もやり取りする状況を十分に表していない。

## 入力はどこまで同じか

- 元の文章ベクトルの再構成は、5分、1時間、日単位の3系列で、12人全員分の全時点について保存済みの入力と一致した。文字数、受信状況、打鍵とその間隔、歩行、扉、電池、カレンダー、回答、訓練対象のラベルは全て元と共通。
- `identity` では同じ文の再登場を識別できる。偶然生じるベクトル間の類似度があり、語義や意味を保存するような学習はしていない。`blank` にも文章の有無と長さは残る。
- `person` と `clock` は、[本人の過去の受信文だけ](text.py)から基準を作る。現在の1時間内の文は基準に使わない。`clock` は日本時間での同時刻を優先する。曜日は限定しない。入力窓は従来のままとし、同じ観測から作れる比較用の履歴を加えた条件である。
- 各条件の文入力は [Substitute](inputs.py) で対象時刻を切り出した直後に差し替える。統計方式の時刻別平均やIDごとの重心、LSTMの再構成と次時刻予測にも反映する。再出現の分類は、予測の固定を終えた後の[集計](results.py)でのみ参照する。

## 再実行する

リポジトリのルートで初回と同じLinux CPU環境を使う。初回の開発用データとJ1のZIPを使う。入力の生成は30組以上の数値配列を照合するが、言語モデルの再実行は必要ない。

```bash
P=experiments.anormal_1101
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORK=$(mktemp -d)
unzip -q anormal-1101-v1-development-data.zip -d "$WORK/prefix"
(cd "$WORK/prefix" && sha256sum --quiet -c anormal-1101-v1-development-data.SHA256SUMS)
python -m "$P.prepare" "$WORK/prefix"
python -m "$P.rhythm" "$WORK/prefix"
python -m "$P.message_content.inputs" "$WORK/prefix" "$WORK/j1"
unzip -q anormal-1101-j1.zip -d "$WORK"
(cd "$WORK" && sha256sum --quiet -c anormal-1101-j1.SHA256SUMS)
python -m "$P.message_content.forecast" "$WORK/prefix" "$WORK/j1" --replay
python -m "$P.message_content.results" "$WORK/prefix" "$WORK/j1"
```

軽量にするため、J1のZIPには文章の変換後の全入力を重ねて格納しない。上の順で入力を生成した後にJ1のZIPを展開する。展開したJ1には元のr39の10モデルと追加した40モデルがあり、`--replay` は50モデルの各5配列を型、形、バイト列まで比較し、`tables/replay.json` に記録する。

## 新規の40試行を再学習する

```bash
NEW=$(mktemp -d)
python -m "$P.message_content.study" "$WORK/prefix" "$NEW" calibrate
python -m "$P.message_content.forecast" "$WORK/prefix" "$NEW"
python -m "$P.message_content.results" "$WORK/prefix" "$NEW" --zip new-j1.zip
```

`calibrate` は入力キャッシュを自動で作る。再開するには同じ作業先を指定する。学習を分割するときは `--seeds 37`、`--seeds 73`、`--seeds 127`、統計方式の `--seeds 0` で実行できる。分けて実行した場合は `python -m "$P.message_content.study" "$WORK/prefix" "$NEW" seal` で全試行を固定してから判定する。訓練の所要時間や学習時刻は実行環境で変わる。

## 集計

- `seeds.csv` は各試行。 `intervals.csv` は個別の95%区間。中心は `setting=clock-sentence`、`contrast=independent`、`scope=macro`。統計方式は1回だけ学習した。
- `by_text.csv` は直近1時間の受信文の再出現別の集計。文なしは `absent`、本人が訓練期に使用した文は `own`、他者だけが使った文は `other`、訓練期にない文は `new`、複数群が混ざった場合は `mixed`。該当する人時間が0の場合は得点を空欄とする。人物別に計算して平均し、適合率・感度・誤警報率は分母が0の人を除く。混同行列は合計を記録する。`pooled_fpr` は合計から求める。
- 全ての群の真陽性・偽陽性・見逃し・真陰性の合計が、それぞれ通期の件数に一致するかを検査する。群ごとのF1の単純平均は全期間のF1と一致しない。1時間の文が未出であっても、前の時間や過去の日の観測に既出の文がある場合がある。
