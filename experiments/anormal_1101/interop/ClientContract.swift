// An offline consumer of 1101-v1 synthetic frames. Compile only with the
// verified shared Swift files listed in client_swift.py. No uploader or UIKit.
import Foundation

// None of these storage / networking symbols may be invoked by the check.
// A dependency on app state should fail the check, not silently use a device.
public enum AppConfig {
    public static var sharedContainerURL: URL? { fatalError("No App Group") }
    public static var appGroupID: String { fatalError("No App Group") }
}
struct NarrativeState {
    var participantID: String { fatalError("No device") }
    var backendBaseURL: String { fatalError("No server") }
    var narrativeEnabled: Bool { fatalError("No preferences") }
}
struct ResearchClock {
    static var calendar: Calendar { fatalError("No presentation scheduler") }
}
struct ResearchEventOutbox {
    func enqueue<T: Encodable>(_ value: T, route: String, id: String,
                               boundTo server: String? = nil) -> Bool { fatalError("No uploads") }
    func flush(baseURL: String) { fatalError("No uploads") }
}

enum Failure: Error {
    case invalid(String)
}

@main struct ClientContract {
    static func decode<T: Codable>(_ type: T.Type, _ body: [String: Any]) throws -> T {
        let bytes = try JSONSerialization.data(withJSONObject: body)
        let model = try NarrativeJSON.decoder.decode(type, from: bytes)
        let result = try JSONSerialization.jsonObject(with: NarrativeJSON.encoder.encode(model))
        guard (result as? NSDictionary) == (body as NSDictionary) else {
            throw Failure.invalid("Fields lost or changed in \(type)")
        }
        return model
    }

    static func typing(_ s: ResearchSessionUpload) throws -> Double {
        let formatter = NarrativeJSON.dateFormatter
        let metrics = TypingMetrics()
        func ms(_ t: Date) -> Int64 { Int64((t.timeIntervalSince1970 * 1000).rounded()) }
        let events = try s.events.map { x -> (String, Date) in
            guard let t = formatter.date(from: x.time) else { throw Failure.invalid("event time") }
            return (x.type, t)
        }
        // The proxy for character inputs excludes taps followed by a synthetic
        // delete 1 ms later. It is unrelated to the number of committed glyphs.
        let deletions = Set(events.filter { $0.0 == "delete" }.map { ms($0.1) - 1 })
        for (kind, t) in events {
            if kind == "key" && !deletions.contains(ms(t)) { metrics.recordKeystroke(at: t) }
            if kind == "delete" { metrics.recordBackspace(at: t) }
        }
        let y = metrics.snapshot(now: s.endedAt)
        guard ms(s.endedAt) - ms(s.startedAt) <= 60000,
              y.totalTypedCharacters == s.typing.totalTypedCharacters,
              y.backspaceCount == s.typing.backspaceCount,
              y.pauseCount == s.typing.pauseCount else { throw Failure.invalid("session counts") }
        var relative = 0.0
        for (a, b) in [
            (y.typingSpeedCPM, s.typing.typingSpeedCPM),
            (y.backspaceRate, s.typing.backspaceRate),
            (y.meanKeyIntervalMS, s.typing.meanKeyIntervalMS),
            (y.longPauseDurationSec, s.typing.longPauseDurationSec),
            (y.sessionDurationSec, s.typing.sessionDurationSec)
        ] {
            if a == nil && b == nil { continue }
            guard let a = a, let b = b else { throw Failure.invalid("missing typing field") }
            relative = max(relative, abs(a-b) / max(1, abs(b)))
        }
        // Date in the Apple and Linux frameworks has floating-point precision.
        if relative > 1e-5 { throw Failure.invalid("typing aggregates") }
        return relative
    }

    static func run() throws {
        NarrativeJSON.dateFormatter.timeZone = TimeZone(identifier: "Asia/Tokyo")
        let prefs = WorkflowPreferences()
        guard prefs.dailyLimit == 4, prefs.gapMinutes == 60,
              QuestionCatalog.template(for: .currentState).cooldown == 10800 else {
            throw Failure.invalid("display limits")
        }
        var counts = [String: Int]()
        var replies = [String: NarrativeEvent]()
        var maximum = 0.0
        while let line = readLine() {
            guard let row = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                  row["dataset"] as? String == "1101-v1",
                  let kind = row["kind"] as? String,
                  let body = row["body"] as? [String: Any],
                  let person = body["participant_id"] as? String,
                  (1101...1112).map(String.init).contains(person),
                  body["received_at"] == nil else { throw Failure.invalid("envelope") }
            switch kind {
            case "session":
                let s = try decode(ResearchSessionUpload.self, body)
                maximum = max(maximum, try typing(s))
            case "narrative":
                let n = try decode(NarrativeEvent.self, body)
                guard let t = n.questionShownAt,
                      n.context.timeOfDay == TimeOfDay.label(for: t) else {
                    throw Failure.invalid("local phase")
                }
                if n.question.kind == .placeCheck || n.question.kind == .taskCheck {
                    replies[n.eventID] = n
                }
            case "research_event":
                let e = try decode(ResearchWorkflowEvent.self, body)
                if e.kind == "context_label" {
                    guard case let .string(qid) = e.payload["question_id"],
                          let n = replies.removeValue(forKey: qid),
                          let choice = n.answer.label,
                          n.participantID == e.participant_id else {
                        throw Failure.invalid("annotation ID")
                    }
                    // The original set of options is not available in 1101-v1.
                    // Supply the observed choice to test axis, ID and time mapping.
                    let q = PendingQuestion(id: qid, participantID: n.participantID,
                        kind: n.question.kind, prompt: n.question.prompt,
                        options: [QuestionOption(label: choice, value: choice)],
                        allowFreeText: false, eventType: n.eventType, detectedAt: n.detectedAt,
                        questionShownAt: n.questionShownAt, context: n.context)
                    guard let expected = ResearchWorkflow.contextAnswer(q, value: choice),
                          expected.count == e.payload.count else { throw Failure.invalid("annotation fields") }
                    for (key,value) in expected {
                        guard case let .string(v) = value,
                              case let .string(other) = e.payload[key], v == other else {
                            throw Failure.invalid("annotation \(key)")
                        }
                    }
                } else if e.kind == "weather_mood" {
                    guard case let .string(w) = e.payload["weather"], WeatherMood(rawValue: w) != nil else {
                        throw Failure.invalid("unknown weather")
                    }
                } else { throw Failure.invalid("research kind") }
            default:
                // Heartbeats use a dynamic dictionary in Swift. They are
                // verified separately at the actual Python receiver.
                throw Failure.invalid("unexpected input")
            }
            counts[kind, default: 0] += 1
        }
        guard replies.isEmpty, !counts.isEmpty else { throw Failure.invalid("unpaired observations") }
        let report: [String: Any] = ["validated": counts, "typing_scaled_max_error": maximum]
        let json = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        print(String(decoding: json, as: UTF8.self))
    }

    static func main() {
        do { try run() }
        catch {
            FileHandle.standardError.write(Data("Contract error: \(error)\n".utf8))
            exit(1)
        }
    }
}
