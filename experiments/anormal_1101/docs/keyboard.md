# キーボードからモデルに届く情報

[communication-keyboard の固定版][repo]（`1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d`）で、どの操作からどの値が作られるかを確認した。[参照した19ファイルの一覧とハッシュ](keyboard-source.json)を添付した。対応するサーバー側の基準は [switch_bot_python の実験開始時の版][server]。確認対象はこの実験の推定に関わる入力と回答である。実験からアプリやサーバーにデータを送信しない。

## 元の記録と推定入力の対応

| 操作と参照した実装 | 端末で記録する情報 | 1101-v1 の扱い |
|---|---|---|
| [記録開始][enable]、[区切り][rotation]、[送信][upload] | フルアクセスがあり、プライベートモードがオフのときに記録。既定の無操作タイマーと最長時間はいずれも60秒。継続中の区切りは `interval`。次のイベントで新規セッションを開始する。 | 5分内の一連の入力を圧縮保存した。端末形式に展開するときだけ60秒で分け、別々の `session_id` を与える。元の最終記録だけが持つ端末情報を前の区間に補わない。再送を想定して分割片すべてに同じ元の受信時刻を使う。 |
| [操作][keys]、[確定文][commit]、[別候補への置換][replace] | `events[]` に `time`、`type`、文字列の辞書 `data`。生の `key` と `kana`、`delete`、`conversion`、`candidate`、`commit` が区別される。 | `key` の時刻、`delete`、`commit.text` を保存する。キーID、方向、入力途中のかな、変換候補の軌跡は合成文から逆算しない。サーバーは同一区間の確定文だけを組み立て、`context.before/after` を重ねない。本文は32次元に変換する。 |
| [打鍵の集計][typing]、[型][types] | 文字入力の数を n とし、速度は n×60÷最初から最後の入力までの秒数。削除率は削除数÷n。平均間隔はミリ秒、休止は2秒を**超える**間隔、継続時間は最初の入力から区切りまでの秒数。測れない速度などは欠測。 | 合成の削除の1 ms前のタップを削除キーとみなし、残りを文字入力の近似に使って `typing` を再計算する。[サーバーの特徴量][features]は `typing` の値を直接使わず、削除キーを含む生の `key` の差と削除回数を使う。両集計は一致する必要がない。 |
| [親アプリの計測][health]、[充電状態][battery]、[予定][calendar] | 歩数、距離 m、階数、活動量 kcal は当日累積。歩行速度 m/s、歩幅 m、左右非対称性 % は直近1時間の平均。電池残量は0〜1。項目ごとに更新日時を保持。 | 累積量、単位、充電、更新時刻と欠測を保持する。歩行3項目は直近1時間内の最後の歩行区間の値で近似した。予定名は空文字とし、開始と終了から件数と予定中かを得る。玄関と寝室の状態は別経路の観測である。 |
| [起動時と表示中][timer]、[状態報告][ping]、[送信項目][heartbeat] | 表示時と表示中の約60秒ごとに判定し、送れるときに `logging_enabled` と `questions_enabled` を報告する。親アプリからはキーボードの記録可否が分からない場合がある。終日の到達保証はない。 | 主実験は原則5分間隔の状態報告を仮定した。収集可と確認された無入力を0回、確認できない状態を欠測として区別する。実際の端末で同じ観測密度が得られるかは別問題である。 |
| [回答中の識別][assessment]、[5項目][state]、[回答の保存][response] | 回答入力中の操作だけに `purpose=assessment` を付ける。現在と一日の振り返りを区別し、気分・疲労・ストレス・集中度・眠気は1〜5。飛ばした項目は省く。 | 回答操作を通常の打鍵列に混ぜない。質問時点の状態を推定し、その回答は受信後の履歴と学習にだけ使う。欠測を0点として扱わない。天気で表す気分は別の4分類。 |
| [拠点とタスクの確認][annotation] | 選択肢内の回答から `context_label` を作る。`axis` は `place` と `task`、ほかに `class_id`、`question_id`、対象の開始と終了を持つ。 | 検出時刻までの5分を対象に、回答が遅れても元の対象区間に結び付ける。ID空間と確認履歴は拠点・行動で分ける。[キーボードでの更新の検算](implementation.md)を参照。 |

質問の表示には[既定値][defaults]と[表示履歴][budget]がある。通常の新規質問は1日4件まで、当日の前の表示から60分以上空ける。[新規の現在状態の質問][cooldown]はさらに[3時間][catalog]空ける。無回答の表示も枠を使う。1101-v1 は1日最大7件の質問機会を作るので、この制約を適用した場合を別に調べる。再表示、支援の追跡、予約の続き、ローカル出題、手動操作などに固有の例外までは再現していない。

## 検査範囲と結果

2031〜2033年の全13,152人日を数えた。391,330件の合成セッションのうち297件が60秒を超え、最長は117.321秒だった。質問機会が4件を超えた日は9,792人日あった。通常の新規質問として上記の条件を当てると、70,309機会のうち49,818機会が残り、元の53,881回答のうち38,150回答が残った。表示を減らしたときに本人の回答行動自体が変わる効果は含まない。

検査する日は各人各年の期首・期末と年間の固定日、回答があった各質問種別の初日、60秒を超えた全セッションの日の和集合とした。選んだ532人日について、[変換後のJSON](../client_view.py)をサーバーの既存の受信型で読み直した。時計は記録上の受信時刻に合わせ、DB、HTTP、実端末を使わない。

- セッション16,443件、質問への回答2,213件、追加の注釈714件、状態報告145,285件が各受信型の検査を通過した。
- 変換前と変換後のそれぞれで一日単位に観測列を作り直し、毎時末にその時間の12区間を照合した。153,216区間×98次元の最大絶対差は **0**。サーバーが作った学習ラベル1,499件の時刻・値・IDも一致した。
- [集計](../reports/prefix/keyboard/audit.json)と[各人各年の結果](../reports/prefix/keyboard/people.csv)を保存した。これは合成記録の変換検査であり、端末の使用頻度、日をまたぐ実機の送信遅延、実際の日本語入力操作や検出性能を保証しない。

### Swift のデータ型と集計関数による照合

同じ532人日を対象に、固定版の `SessionLogger`、`NarrativeModels`、`TypingMetrics`、`QuestionCatalog`、`ResearchModels`、`ResearchWorkflow` の6ファイルを変更せずに Linux の Swift 6.1.2（言語モード5）でコンパイルした。[検査プログラム](../interop/ClientContract.swift)は、保存領域、端末設定、ネットワークを参照したら停止する。Swift のデータ型でセッション16,443件・回答2,213件・注釈714件の本文を復号して再度JSONに変換し、キーと値が保持されることを検査した。状態報告は端末側で動的な辞書を使うため、上記のPythonの検査だけを行った。

- 打鍵数・削除数・休止数・欠測の有無が一致した。速度、削除率、平均打鍵間隔、休止時間、入力継続時間の各値に対する誤差を `|Swift値 − 合成値| / max(1, |合成値|)` で測ると、最大は3.61×10⁻⁶未満で、許容差10⁻⁵に収まった。時刻を浮動小数点数に変換する処理を含む。
- 質問時の時間帯、回答から作る拠点・行動の種別とID、対象5分間、天気の列挙値、質問数と間隔の既定値も照合した。選択肢の全候補は記録にないので、本人の選択だけを関数に渡した。表示や候補生成の動作は対象外。[検査結果と入力・検査コードのハッシュ](../reports/prefix/keyboard/swift.json)を保存した。

### 最終年の2経路を同じ手順で検査した結果

2034年の本条件と別シナリオを合わせた8,760人日では、260,220件のセッションのうち217件が60秒を超えた。最長は129.169秒だった。質問機会が4件を超えた日は6,508人日。通常の新規質問として間隔と表示数の制限を当てると46,720機会のうち33,179機会、回答35,655件のうち25,306件が残る。これは2経路を検査した件数であり、別の24人から実測した値ではない。

同じ抽出規則で選んだ367人日について、サーバー側で入力セッション11,150件、回答1,563件、注釈506件、状態報告100,698件を読み直した。105,696区間×98次元の最大絶対差は0で、学習ラベル1,057件も一致した。さらにSwift側で同じセッション、回答、注釈を読み書きし、打鍵指標の上記の誤差は最大6.67×10⁻⁷未満だった。Linux上での型と集計の検査で、iOS実機上の送信頻度や質問の表示は検証していない。

[最終年の集計](../reports/final/keyboard/audit.json) ／ [人物・経路別](../reports/final/keyboard/people.csv) ／ [Swiftでの照合](../reports/final/keyboard/swift.json)

## 打鍵から98次元の入力までを追う

[入力例のCSV](../reports/prefix/keyboard/inputs.csv)には、架空の人物1108について、2033年7月31日の2区間をまとめた。正解や当人の回答は読まず、端末形式に変換した後にサーバーの特徴抽出器で再計算し、学習時に保存した入力と照合した。どちらの区間も開始時刻を含まず、終了時刻を含む。同じ1時間の最後までに届いた情報だけを使う。

| JST | 端末形式の合成記録 | サーバーでの計算とモデル入力 |
|---|---|---|
| 07時00分〜07時05分 | 「水筒にお茶入れたら準備できる。いつもの角で合流しよう。」の確定文は27文字。07時04分に受信。36回の打鍵のうち3回が削除。残る33回の文字入力の平均間隔は456.125 ms。 | 全36打鍵の平均間隔は427.314 ms（0.0071219分）。打鍵数は `log(1+36)` で3.610918、個人の学習期間の平均0.353069と尺度0.981642で標準化して3.318775。08時00分の推定に使う。 |
| 20時40分〜20時45分 | 20時42分09.324秒からの入力は60秒で区切られた。次の入力は20時43分12.138秒。2件をともに20時43分55秒に受信。 | 合計65打鍵、削除16回。分割をまたぐ間隔も含め全打鍵の平均は1,354.3125 ms。削除数は標準化後に上限の6になる。21時00分の推定に使う。 |

`receiver` は特徴抽出後の値、`observed` はその数値が得られたかを示す。初めの33次元は `center` を引いて `scale` で割り、±6に収め、欠測成分は0にする。続く33次元は観測マスク、最後の32次元は確定文ベクトルを√32倍したもの。変換後の列が `model`。このCSVは短期入力の例であり、回答履歴・中長期の集約・周期特徴は別に計算する。

## 手元で確認する

本体リポジトリのルートで、`LAB` に展開済みデータのディレクトリ、`KBD` に上記コミットのキーボードのルートを指定する。キーボードのソースの照合が不要な場合は `--keyboard "$KBD"` を省ける。

```bash
P=experiments.anormal_1101
python -m "$P.client_view" "$LAB" 1101 2033-07-01 sample.jsonl
python -m "$P.client_audit" "$LAB" --keyboard "$KBD"
# prepare の後で作成。--minutes は午前0時からの経過分で、区間の開始を指す
python -m "$P.inspect_input" "$LAB" example.csv --person 1108 --day 2033-07-31 --minutes 420 1240
# Swift の確認は任意。Swift コンパイラと固定した外部ソースがある場合に実行
python -m "$P.client_swift" "$LAB" --keyboard "$KBD"
python -m pytest -q experiments/anormal_1101/tests/{test_client_view,test_interop}.py
```

JSON Lines の1行はオフラインの検査用レコードである。端末からの内容に当たる `body` と、仮想サーバーが受け取った `received_at`、送信先を表す文字列 `route` を分けた。送信処理はない。`event_type=synthetic`、表示文言、時間帯、直近の入力の有無、空の予定名など一部は表示・型検査用の代替値である。実際のUUIDや送信順序、権限、質問を出す全条件、保存トランザクション、サーバー側の照会や認証は検査対象外。iOS向けアプリをビルドして動作確認した結果ではない。最終年の照合は主要採点後に `--final` で行う。

[repo]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/tree/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d
[server]: https://github.com/shunsuke-tanaka-creator/switch_bot_python/tree/e0c7815a658430f00663d3955354c7ba6931d122
[features]: https://github.com/shunsuke-tanaka-creator/switch_bot_python/blob/e0c7815a658430f00663d3955354c7ba6931d122/research/data.py#L187-L249
[enable]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L189-L216
[rotation]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/SessionLogger.swift#L95-L174
[upload]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L237-L251
[keys]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L1097-L1159
[commit]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L570-L577
[replace]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L1193-L1197
[typing]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Narrative/TypingMetrics.swift#L41-L82
[types]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Narrative/NarrativeModels.swift#L184-L251
[health]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/App/ResearchContextCollector.swift#L74-L119
[battery]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/App/ResearchContextCollector.swift#L40-L55
[calendar]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/App/ResearchContextCollector.swift#L172-L182
[timer]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L313-L323
[ping]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L686-L692
[heartbeat]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchAPIClient.swift#L41-L57
[assessment]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchSessionEvents.swift#L1-L15
[state]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchWorkflow.swift#L219-L231
[response]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L844-L858
[annotation]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchWorkflow.swift#L100-L125
[defaults]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchWorkflow.swift#L43-L53
[budget]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Research/ResearchWorkflow.swift#L190-L200
[cooldown]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Keyboard/KeyboardViewController.swift#L666-L683
[catalog]: https://github.com/shunsuke-tanaka-creator/communication-keyboard/blob/1c39b779fc5f6e2cbdd524dd35b02cb454b73a3d/MozcFlickKeyboard/Shared/Narrative/QuestionCatalog.swift#L15-L24
