# お天気分・質問・生活パターン

現在の入力契約は `research/events.py` の `research-v2` です。GPS分類、GPSの場所遷移・行き先予測は削除しました。拠点・タスクの仕様と構成の違いは[行動Context](behavior-context.md)を参照してください。

| kind | 主なpayload | 用途 |
| --- | --- | --- |
| `weather_mood` | weather、任意のquestion_id | happy/normal/sad/angry。5尺度の正解へ換算しない |
| `typing_reason` | question_id、reason | 誤入力・推敲・変換・不明を区別 |
| `context_label` | axis、class_id、start、end、question_id | GPSなしの拠点/タスク本人確認 |
| `context_name`, `context_merge` | 契約に沿うID/軸 | 命名・統合 |
| `intervention_outcome` | question_id、action、executed、helpfulness | 実行と役立ちを区別 |
| `question_state` | question_id、state | shown/scheduled/deferred/declined/stop/resume |
| `preferences` | questions_enabled、exercise_proposals_enabled、daily_limit、gap_minutes等 | 共通設定 |

`POST /api/research/{participant}/events` は参加者・イベントIDで冪等。`received_at` はサーバーが付与します。旧 `place_visit` には互換ACKを返すだけで新規保存せず、既存DB内のGPS行も学習・表示へ使いません。

既定は合計4件/日・60分間隔。current 1、night 1、weather 1、place/taskを日替わり1とし、夜枠を予約します。予定中・観測不足・8時前には出ない場合があります。typingReason/breakCheck/supportOutcomeの自動提案を使う場合はdaily_limitを明示的に5以上にします。運動提案は個別の明示的な有効化によって既定の4件枠も使用できます。イベント起点の提案が優先される場合、4定期枠の全件発行は保証しません。表示履歴と有効な予約で複数画面を調整します。

<!-- 追加: トポロジカル状態ベースの運動提案とデータゲート。 -->
以下のGrowingMapによる生活パターン・状態別歩数・運動提案は `research_architecture=legacy` に限る。Discoveryは共有モデルの埋め込みを使い、状態別歩数の計算・運動提案を停止する。新しい休憩支援は[Discovery休憩支援](discovery-support.md)のモード・質問予算条件に従う。

運動提案は `exercise_proposals_enabled` の既定が無効で、歩数データ提供とは別に有効化する。共有予算の既定4件/日でも選択可能だが、08:00–24:00の共通提示制限、夜枠予約、間隔、介入上限、停止、同日同状態1回を守る。新規選択は夜の振り返りを優先するため22:00未満に限る。

比較量は、GrowingMapの同じ状態（場所・アクションIDを条件とするプロトタイプ）で**観測した日累積歩数**であり、状態内で歩いた量ではない。参加者・端末・状態を分け、今日の実際の計測時刻以前に観測された過去の日累積値から、各日最後の1件を選ぶ。曜日別・時間帯別の基準や欠測補完は導入しない。1日1件でも3出現日で暫定、5出現日で正式となり、中央値を通常値、25パーセンタイルを下限とする。

今日の最新の有効な実測値と、同端末の当日最後の永続化済み状態結合を別の根拠として使う。セッションに取り込む時点の計測鮮度15分は維持するが、取り込み済みの当日実測値は15分経過後も計測時刻を明示して利用する。現在までの歩数や状態の継続は推定しない。正の累積値はその日に歩数が記録された証拠として扱い、継続携帯の証拠とはしない。中央値との差500歩以上かつ25%以上、25パーセンタイル未満という閾値は維持する。計測なし・状態結合なし・基準不足・同日カウンタ減少では抑止する。結合は保存済みの同時期・同端末の状態観測に限り、元データの変更や未観測区間への歩数配分は行わない。詳細は[運動提案パイプライン](exercise-proposals.md)を参照。

サーバーURL設定済みのiOSでは200の質問のみ表示し、204/通信失敗ではローカル質問へfallbackしません。URL未設定時のみローカルTriggerを利用します。

`/research/{participant}/insights` は天気・本人の条件付き基準・探索的曜日傾向・入力修正・生活パターンを表示します。Legacyの生活パターンは入力操作と周期時刻の数値特徴を使い、場所・アクションIDが異なる観測を別ノードに保つGrowingMapの増殖型プロトタイプで、原著GWR/Graph Transformerの実装ではありません。Discoveryでは共有モデルの埋め込みとDiscoveryMapを表示します。旧クライアントのため `places` 応答枠は空で残します。

[README](../README.md)の検証手順を使用します。テストの通過は実データの有効性や医学的な診断性能を示しません。
