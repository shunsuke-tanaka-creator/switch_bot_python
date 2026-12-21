"""Four-way self-report classifier on the frozen Discovery representation."""
from datetime import timedelta

import numpy as np

CLASSES = ("happy", "normal", "sad", "angry")


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def fit(train, validation):
    metrics = dict(train_n=len(train), validation_n=len(validation))
    if len(train) < 10 or len(validation) < 3 or len({y for _, y in train}) < 4:
        return None, dict(metrics, status="insufficient_labels")
    x = np.stack([v for v, _ in train]).astype(float)
    mu, scale = x.mean(0), x.std(0).clip(min=0.05)
    x = np.column_stack(((x - mu) / scale, np.ones(len(x))))
    y = np.eye(4)[[i for _, i in train]]
    w = np.zeros((x.shape[1], 4))
    step = 1 / (np.linalg.norm(x, 2)**2 / len(x) + 0.01)
    for _ in range(250):
        w -= step * (x.T @ (softmax(x @ w) - y) / len(x) + 0.01 * w)
    head = dict(mean=mu.tolist(), scale=scale.tolist(), weights=w.tolist())
    hits = sum(predict(head, v)["label"] == CLASSES[i] for v, i in validation)
    return head, dict(metrics, status="trained", accuracy=hits / len(validation))


def predict(head, vector):
    if not head:
        return dict(status="insufficient_labels", label=None)
    x = (np.asarray(vector) - head["mean"]) / head["scale"]
    scores = softmax(np.append(x, 1.) @ head["weights"])
    if not np.isfinite(scores).all():
        return dict(status="invalid_features", label=None)
    return dict(status="estimated", source="model", label=CLASSES[scores.argmax()],
                scores=dict(zip(CLASSES, scores.tolist())), calibrated=False)


def examples(rows, at, boundary, end, dt):
    for row in rows:
        p = row["payload"]
        if row["kind"] != "research_event" or p.get("kind") != "weather_mood":
            continue
        label = p["payload"].get("weather")
        t = dt(p.get("occurred_at") or row["at"])
        cutoff = boundary if t < boundary else end
        received = max(dt(row["at"]), dt(p.get("received_at") or row["at"]),
                       dt(p.get("_available_at") or row["at"]))
        if label in CLASSES and at - timedelta(days=28) < t < end and received < cutoff:
            yield row.get("participant", ""), t, CLASSES.index(label), t < boundary
