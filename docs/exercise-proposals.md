# 運動提案パイプライン（Legacy）

`research_architecture=legacy` の歩数比較と共有質問キューの実装仕様。
Discoveryは同端末・同じ時計時刻までの日累積で比較する。既定有効で、換算と共有キューは共通。詳細は[Discoveryの提案と本人設定](life-pattern-discovery.md#提案と本人設定)を参照。
参加者の入力原文・既存レコードの更新や、未観測区間への歩数配分は行わない。

## 取り込みと状態結合

1. `POST /api/sessions` がセッションを保存する。再送時も最初に受理した原本から派生データを作る。
2. `persist_step_snapshot` が、非負・有限の `context.step_count` と `measurement_updated_at.step_count` を検証する。計測とセッション終了が同じJST日で、終了までの経過が0–900秒の場合のみ `step_snapshot` を追加する。不正な任意Contextは歩数だけを除外する。
3. セッション受信時と研究Contextワーカーで `persist_state_step_snapshots` を実行する。保存済みの打鍵・Contextから再構成したGrowingMap状態割当てのうち、同端末・同日でセッション終了との距離が15分以内の最寄りを使い、`state_step_snapshot` を冪等に追加する。歩数payloadに `place_id` は不要。
4. サーバー受信から15分を超えたことだけでは結合対象から除外しない。遅延同期でも実在する同時期の打鍵窓と場所・行動のContextが揃えば結合する。状態の証拠がない日を別の日・端末から補わない。

GrowingMapは場所・アクションIDが違う観測を分離する。同じ場所・行動でも入力特徴と周期時刻の特徴によって複数のプロトタイプになることがある。この既存の状態定義は変更しない。完了した10分打鍵窓と20以上の挿入操作が必要で、打鍵やContextが足りなければ状態結合は作られない。

## 比較量と根拠

比較量 `measurement_basis=state_conditioned_daily_cumulative` は、**その状態で観測した日累積歩数**。以前の「短い間隔の累積差分を後側状態の歩数とする」方式から変更した。状態での移動量や滞在中の活動量を表さない。

- 当日は参加者の最新の有効な歩数実測を選ぶ。同端末の当日最後の有効な状態結合を比較する状態として選び、`evidence_id` と `state_evidence_id` を別々に残す。最新の歩数が未結合でも、当日に別の状態結合があれば利用できる。
- 過去は同じ参加者・端末・状態に限り、今日の実測時刻と同じ時計時刻以前に実測された値を使う。各日最後の1件だけを基準値として採用し、3日で暫定・5日で正式とする。複数観測の日も1票。欠測日は0として扱わない。
- 例えば今日14:00の実測と、過去20:00にしかない実測は比較しない。過去13:00の実測は採用できる。過去14:00の値を補間する処理はない。曜日や時刻帯別の分布は作らない。
- 計測から15分以内を `measurement_freshness=recent`、それを超える当日計測を `same_day` として時刻・経過秒数を返す。最新計測から現在までの増加や、観測状態の継続は推定しない。翌日の計測として持ち越さない。
- 当日の正の累積値を `carry_evidence_kind=positive_daily_counter` として残す。その日に歩数が記録されたことだけを示し、端末の継続携帯や現在の活動の証拠とはしない。同端末・同日のカウンターが減少した日は無効にする。

判定は引き続き、今日の観測値が過去のp25未満、中央値との差が500歩以上かつ中央値の25%以上。これらの研究閾値の校正は変更していない。

候補は不足歩数÷100歩/分を歩行相当分数とし、3.0/METsの比で換算して5分単位に切り上げ、最大4件を返す。換算表は歩行3.0・速歩4.3・階段8.0・自転車6.8・ジョギング7.0・ストレッチ2.3・ラジオ体操4.0を維持する。

| insufficient_dataの理由 | 意味 |
| --- | --- |
| `today_step_measurement_missing` | 当日に使える実測がない。前日の値は使わない |
| `step_device_identity_missing` | 最新計測の端末IDがなく、同端末の履歴であることを確認できない |
| `today_state_assignment_missing` | 最新計測の端末について当日の有効な状態結合がない |
| `daily_step_counter_decreased` | 当日の同端末カウンターが途中で減少した |
| `device_carry_not_observed` | 当日の実測が0で、歩数記録の証拠がない |
| `state_baseline_too_short` | 比較時刻の条件も満たす同状態の日数が3日未満 |

## 発行・提示条件

`GET /api/questions/pending/{participant}` → `Engine.pending` → `QuestionQueue.pending` が共有キューを予約し、`question_issued` を保存する。キーボード・親アプリ・通知は同じ未完了のIDを使う。200のテキスト質問に選択肢とPMTT根拠が入り、質問なしは204。iOS専用の運動UIは必要ない。

| 条件 | 既定・動作 |
| --- | --- |
| サーバー構成 | `research_enabled=true` のローカル研究API、または `research_upstream` への転送が必要。実計算はLegacy |
| 明示的有効化 | 実参加者のpreferencesで `exercise_proposals_enabled=true`。既定false |
| 全質問・介入 | `questions_enabled` と `interventions_enabled` がtrue |
| 時刻 | 共通提示08:00–24:00 JST。新規運動提案は08:00–22:00。22時以降は夜の振り返りを優先。22時前の未完了予約は期限内なら共通提示時間内で再利用可能 |
| 最新の予定 | 2時間以内の計測に含まれる進行中のカレンダー予定があれば抑止 |
| 既存予約 | 別の有効な未完了質問を優先する。運動予約は再提示前に不足・状態・計測根拠を再評価 |
| 共有予算 | 既定 `daily_limit=4`。運動の明示有効化でこの枠を使える。夜用の1枠を22時まで予約 |
| 間隔 | 既定 `gap_minutes=60` |
| 介入上限 | breakCheckとexerciseProposalの合計、既定 `intervention_limit=2` |
| 不足 | exerciseの `status=available` かつ `low=true` |
| クールダウン | 同日・同状態で1回。辞退・期限切れでも発行履歴は残り、同状態へ再発行しない |
| 他の支援 | 予算拡張時の既存休憩提案・フォローアップが優先される場合がある |

既定4枠をすでに定期質問で使った日や夜予約しか残らない時間には、運動を有効にしていても出ない。質問予算は `server-config` の独自キーではなく、実参加者のpreferencesイベントで管理する。一般のtypingReason/breakCheck/supportOutcomeは従来どおり5件以上の予算が必要。

`/api/research/{participant}/proposal-preview` では同じセレクターの抑止ゲートを読み取り専用で確認できる。`/api/research/{participant}/insights` は計測時刻・比較根拠・基準日数・抑止理由を返す。PMTTには計測・状態・過去の日別根拠と提案のつながりを残す。

実際の本番発行には、新しい計測、根拠のある状態結合、比較可能な過去3日以上と共有予算の空きが必要。コード・合成データのAPIテストだけでは実参加者の計測到着や画面での表示を保証しない。
