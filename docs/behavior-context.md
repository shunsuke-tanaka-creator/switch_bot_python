# GPSを使わない拠点・タスク推定

本書の独立ContextLSTM、類似度0.8/0.65、未確認候補上限64、独立学習workerは `research_architecture=legacy` の仕様です。Discoveryでは共有エンコーダとDiscoveryMap（閾値0.88、未確認候補上限256）を使い、独立Context学習workerは起動しません。Discoveryの詳細は[生活パターン発見](life-pattern-discovery.md)を参照してください。

## 今回の変更

`/research/p001/context` に現在の候補・推定、本人確認、命名、時間区間の訂正、統合、1日の振り返りを追加した。iPhoneの「生活の気づき → 履歴・傾向・トポロジー → 拠点とタスク」から開ける。

拠点とタスクは別のID・特徴空間・本人回答を持つ。同じ机で仕事からゲームへ切り替えた場合は拠点を維持してタスクを変更する。別の場所でも同じ仕事をするならタスクを維持する。部屋名や文章だけで拠点の境界を決定しない。

GPS訪問・匿名GPS場所ID・Wi-Fi識別情報・BLEのRSSIを使用しない。SwitchBotの開閉状態、入力操作・確定本文、鮮度付きの端末Context、時刻・曜日は使用する。既存の過去ログは削除しない。旧iPhoneから届く `place_visit` は成功応答で受け流し、追加保存しない。既存GPSマップから行き先の質問も生成しない。

## 学習と限界

- `ContextLSTM` は既存と同じMicro（5分〜1時間）、Meso（日）、Macro（過去4週＋当週）の三階層構造を用いる。疲労などの既存モデルとはチェックポイント・学習ゲートを分離する。疲労の回答不足で拠点の学習まで止まらない。
- 共通の三階層表現から、32次元の拠点表現と32次元のタスク表現を別々に出す。次の1時間の観測特徴を予測する自己教師あり損失と、本人確認済みの同一軸のIDを近づけ、異なるIDを離す損失を併用する。タスクの違いを自動的に別拠点の正解にしない。
- 本人の回答・訂正・モデル推定は入力特徴にしない。質問回答操作も既存の `purpose=assessment` により除外する。取得できないセンサー値をゼロとして観測した扱いにしない。
- 直近28日・最大240時点を対象にする。最小12時点・3日を要求し、さらに日単位の学習/検証/テスト分割が必要。これは学習を開始する下限であり、精度を保証する条件ではない。1週間から開始できるが、曜日ごとの習慣には複数週必要。
- 正規化は学習側だけで計算。訓練には境界前に届いていた回答と統合情報だけを使う。遅れた訂正で当時有効だった回答を消さない。自己教師ありの次時点ターゲットも分割境界をまたがせない。テストは明示した比較実行時のみ評価する。
- 未回答の観測は正解ラベルにしない。未知のまとまりは特徴の類似性から自動作成するが、**拠点かタスクかの意味を保証するのは本人確認を含む学習であり、無回答だけで分離できる保証はない**。候補は確定表示しない。
- 初期の探索的表示条件は、同じクラスの学習支持2日以上、軸の検証2件以上・正解率0.5以上、類似度0.8以上、次候補との差0.08以上。単一候補だけでは確定しない。類似度0.65未満は候補IDも表示しない。これらの値は実データで校正済みの確率ではない。
- 未学習・観測が古い・モデルが予測時刻より未来に学習された場合は、モデルの場所・タスクを表示しない。固定ドアの定期広告だけで本人の存在を確定しない。新しい回答・分割・統合が入ると、再学習するまで古いモデルの断定を抑制する。
- 再学習時は命名済みIDと候補の元観測を新しいモデルで再埋め込みする。古い重心と新しい埋め込みを混ぜない。未確認候補は各軸64個を上限にし、本人が作成したIDは勝手に消さない。
- `text_model` が設定されていれば既存のローカルSentenceTransformerを使用する。未設定時は文字n-gramであり、**文章の意味理解とは扱わない**。意味を利用する実験では、既存の [モデル配置手順](research.md) に従い同一モデルを設定する。本文を外部APIに送信しない。

## タスクIDに作業の種類を付ける

タスクを確認したら、キーボードで必要に応じて既存の24種類から選べる。「あとで」を押しても、確認したタスクIDは残る。たとえば資料作成と日程調整の両方に「デスクワーク」を選んでも、別のIDのまま扱う。表示例は「デスクワーク（#A1B2C3）・前回…」。6桁の記号は画面上で区別するためのもので、保存・照合には元のタスクIDを使う。

- 実際に発行した `taskCheck` の `unclassifiedTaskIDs` には、選択肢のうち未分類のタスクIDだけを返す。「わからない」、拠点、プレビューは対象外。発行済みの質問文・選択肢と観測区間は書き換えない。質問の上限・間隔は変えない。
- `POST /api/research/{participant}/events` の `task_category` で `class_id` と `activity` を追記する。直後の選択には `question_id` も付ける。同じ参加者が実際にそのIDを選んだ `context_label` が届くまで、先着した分類は表示しない。再送は同一イベントIDで重複を防ぐ。
- `GET /api/research/{participant}/task-categories` は、区間の訂正・統合後も確認が残るタスクだけを返す。ここからの変更は質問IDを付けず、解除は `unclassified`。後から届いた古い質問の回答で変更を取り消さない。他のIDへの統合時も分類を自動で移さない。
- 分類は表示用の情報。既存の `activityCheck`、モデル入力、学習ラベル、過去の推定結果とは別に扱う。分類に入力原文や自由記述は送らない。

Ubuntuへ中継する構成では、Ubuntuの研究サーバー、Macの中継サーバー、iPhoneの順に更新する。Macだけで運用する場合はMacを先に更新する。旧版の質問では分類を促さない。

## 質問と訂正

`placeCheck` / `taskCheck` は既存の共通質問上限（既定4回/日、60分間隔）を使い、拠点・タスク確認は合計1回/日、前回の軸と交互。夜の振り返り枠を残す。質問には既存候補、新しい拠点/タスク、わからない、拠点の場合は移動中を表示する。既定4枠では current 1・night 1・weather 1・context 1を優先し、イベント提案は上限5以上で有効になる。

選択肢とWebの説明は、名前 → 最後の本人確認日時 → 未確認候補の元記録日時、の順で生成し、生ID・ID末尾を表示しない。同名は確認の有無・日時（分まで）、最後は決定的な候補番号で区別する。本人確認区間のみを統合後のノード別にJSTで集計し、発行までに受信した訂正を優先して重複を除く。部分訂正後に残る区間も一件として数える。時間帯補助は確認3区間以上・最多60%以上の場合だけ付ける。モデル推定の集計とは混ぜず、判断できない場合は「わからない」を案内する。

発行時に質問IDで `question_presentation` を保存し、`format=descriptive-v1`・軸・候補ID・提示valueの順序・valueごとのラベル根拠（`name` / `last_confirmed` / `anchor`、特殊選択肢の固定名は `name`）を記録する。`question_presentation(rows, question_id, at)` で参照可能。スマホpayloadの契約と発行済みの文面・順序は維持し、プレビューは保存しない。提示方式による学習の採用判断・ハイブリッド割付は次段階。

回答は質問発行時までの5分間のラベルとして保存する。通信が遅れた回答を、その後の新しい場所の正解として使わない。親アプリ・キーボードの回答は永続outboxで再送され、同じ質問IDの重複回答は二重保存しない。

Web画面では任意の過去区間を拠点・タスクそれぞれで訂正できる。分割は区間を選び別IDへ割り当てる操作。統合・命名も追記する。名前だけの変更は学習ラベルを作らない。

## 拠点ID・タスクIDの履歴

「拠点とタスクの履歴」で記録の種類と日付（日本時間）を選ぶ。日付を解除すると最新から過去にさかのぼれる。IDとモデル情報は画面上のチェックを入れたときだけ表示する。

- **その場の推定**：保存済みの `context_inference` を観測日時順に表示する。ID・候補ID・当時の名前・判定状態は現在のマップから引き直さない。更新後は、同時点の本人回答を優先した場合も、置き換える前のモデル出力を別に残す。
- **本人の記録・訂正**：`context_label` を回答日で検索する。対象は開始時刻を含まず終了時刻を含む区間。後日の訂正も元の回答も確認できる。「対象外」は、その回答で尋ねていない軸を表す。
- **学習時の割り当て**：新方式（`discovery`）で実記録だけを学習し、採用されたモデルについて、学習区間ごとの割り当てを `context_assignment` に追記する。観測日時と記録日時を区別する。同じ観測を別のモデルが学習した場合は両方を残し、同一モデル・同一時点の再保存は重複しない。自動割り当ては未確認の候補であり、正解ラベルや当時のライブ推定ではない。検証・テスト区間はこの割り当て履歴に含めない。

`GET /api/research/{participant}/context/history?source=live&day=2026-12-01&limit=48`。種類は `live`（既定）、`answers`、`training`。日付は省略可。1ページは1〜100件（既定48件）で、続きは同じ条件に `cursor=<next_cursor>` を加えて取得する。先頭の取得後に届いた記録は、先頭から再取得したときに反映される。既存の `/context` の履歴上限や「1日の振り返り」は変更しない。この履歴APIは入力本文や特徴量を返さない。

自動記録には研究サーバー側で `research_enabled=true` が必要。転送元ではなく転送先が保存・検索する。更新前に保存していない推定や学習時の割り当ては復元しない。閲覧だけでは推論・学習を開始しない。

## Macで研究を明示的に有効化する場合

既定のMac収集は自動学習OFF。MacでLegacyの独立Context学習を自動実行する場合は、既存のサーバー設定（IP、許可端末、DB、機器名）を維持し、`research_architecture` を `legacy` に明示する。全体例は `deploy/mac-research.example.json`。例のIPで既存設定を上書きしない。

```json
{
  "research_enabled": true,
  "research_architecture": "legacy",
  "research_require_cuda": false,
  "research_upstream": "",
  "context_device": "cpu",
  "context_epochs": 12,
  "context_train_interval_seconds": 3600
}
```

`research_enabled=true` の非upstreamサーバーでは、学習・推論は別workerで既存収集を継続する。Legacyの独立Context学習は各周回の処理後に `context_train_interval_seconds`（既定3600秒、下限60秒）待機し、推論結果の保存は各周回の処理後に60秒待機する。実行間隔には処理時間が加わる。既定では自動研究workerを起動しない。翌日には前日の振り返りを別レコードに保存する。後からの訂正は画面の「振り返りを作成・更新」で再反映できる。当時のライブ結果は変更しない。

依存関係を更新する（サーバー停止・DB/モデルのバックアップ後）。

```sh
.venv/bin/python -m pip install -r requirements-ml.txt
```

期待：依存パッケージがインストール済み、または `Successfully installed`。
意図しない出力：`ERROR`、対応ホイールなし。PythonとOSに対応したPyTorchを用意し、収集用の既存環境を壊さない。

手動学習と、最終評価を含む比較実行：

```sh
.venv/bin/python -m research.cli --participant p001 context-train --device cpu
.venv/bin/python -m research.cli --participant p001 context-train --device cpu --evaluate-test
```

意味特徴を使う場合は両方に `--text-model /実際のモデル保存先` を付ける。常駐設定の `text_model` と同じものを使用する。
期待：JSONの `status: trained` または、データ不足時の `insufficient_observations` / `insufficient_split`。テスト評価は `test.place` / `test.task`。
意図しない出力：`Traceback`、`text_model must be an existing local model directory`。パス・依存を確認する。合成データの成功は実精度の証明ではない。

## MacからUbuntuへの切り替え

同じコードを使用する。収集はMacに残し、学習・推論だけUbuntuへ移せる。同じ特徴版・文章モデルのチェックポイントはCPUへmapして読み込む設計。v1はv2コードで利用せず、元ファイルを残して再学習する。実機のCUDA/MPS動作はこの変更環境では未確認。

1. 一貫した引き継ぎのため、Macの収集・学習サーバーを一時停止する。
2. Macで全記録とモデルを1ファイルに書き出す。

```sh
.venv/bin/python -m research.cli --participant p001 export-bundle data/private/context-transfer.zip
```

期待：`status: exported`、レコード数と保存先。本文を含む非公開の移行ファイルで、Gitへ追加しない。
意図しない出力：`BlockingIOError` は学習ロック競合。停止後に再実行する。

3. ZIPをUbuntuへコピーする。意味特徴を使用している場合、**同じ文章モデルのディレクトリも別途コピー**する。ZIPには外部の文章モデル本体を含めない。
4. Ubuntuの新しい空のDB・モデル保存先へ取り込む。

```sh
.venv/bin/python -m research.cli --participant p001 import-bundle data/private/context-transfer.zip
```

期待：`status: imported` とレコード数。ID・命名・訂正・モデル重みを保持する。
意図しない出力：`Destination participant/models must be empty`、`Bundle integrity failure`。既存データを上書きせず停止する。新しい保存先を指定するか、内容を確認してから移行する。

5. Ubuntuで `deploy/ubuntu.example.json` を参考にIP/許可端末を設定。この例はDiscovery用なので、移行した独立Contextを使うUbuntu側の設定では `research_architecture` を `legacy` に明示する。CPUで使うなら `research_require_cuda: false`、GPUなら対応PyTorchを導入。`context_device` は `cpu` / `cuda` / `auto`、Macへ戻す場合は `cpu`。文章モデルのパスはUbuntu側へ変更できるが、内容が一致しないと推論は停止する。
6. Macは `research_enabled: false`、`research_upstream: "http://UBUNTUのTailscaleIP:8000"` にする。Ubuntuから既存の差分同期を開始する。iPhoneの接続先はMacのまま。詳細は [差分同期の手順](research.md)。upstream設定時はMacの研究ワーカーを停止するため二重学習しない。
7. 両サーバーを起動し、iPhoneからログ受信・質問・拠点画面を確認する。Macへ戻すときも、最新のデータを同じ手順で新しい保存先へ戻し、upstreamを空にする。

## 検証範囲

既存Pythonテストの対象は、三層と両出力への勾配、GPS/回答の特徴混入防止、学習・日付分割、拠点とタスクのラベル独立性、未学習/古い観測の抑制、質問の型と再送、訂正・統合、元のライブ履歴保持、全記録とCPUモデルの移行。2026-11-12にLinux CPU / PyTorch 2.15.0+cpuで、このテストを含む88件が成功した。実データ・GPU・実機の検証とは区別する。

ユーザーの実ログをこの環境で取得・学習していない。実データ精度、Mac本番の処理時間、Ubuntu実機GPU、iPhoneのXcodeビルド・実機通知は未検証。特に観測が同じ二つの場所は区別できないことがある。候補・不明と本人確認を維持する。

有効なvalidationターゲットが0の場合は `insufficient_validation` とし、activeを昇格しません。未確認候補を含めた推論時のクラス集合と同じ集合でvalidation/testを集計します。
