"""Post-hoc text reuse strata. This code is never called by a predictor."""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from .common import FINALS, HOURS, PEOPLE, PREFIX, corpus
from .quality import dump_csv

NAMES = ("no_message", "self_exact", "other_exact", "similar", "less_similar")
MIN_SIMILARITY = 0.80


def messages(stream):
    bins = stream["session_bin"].astype(np.int64)
    arrived = (bins + 1) * 300 - stream["end_offset"] + stream["receipt_lag"]
    hour = bins // 12
    text = stream["text"]
    ok = (text != "") & (arrived <= 3600 * (hour + 1))
    clocks = hour[ok]
    if len(np.unique(clocks)) != len(clocks):
        raise ValueError("Expected at most one commitment in an hour")
    return clocks, text[ok].tolist()


def _tokens(s):
    body = "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold() if unicodedata.category(c)[0] not in "PZS"
    )
    # Include an isolated short utterance in its entirety. Avoid a zero vector.
    if len(body) < 3:
        return [body or s]
    return [body[j : j + 3] for j in range(len(body) - 2)]


def maximum_overlap(reference, queries, chunk=128):
    """Maximum cosine on sets of normalized character 3-grams.

    Include query-only trigrams in denominators. Neither IDF nor any quantity
    estimated from the evaluation distribution is used.
    """
    ref = sorted(set(reference))
    new = sorted(set(queries))
    if not new:
        return {}
    if not ref:
        return dict.fromkeys(new, 0.0)
    encoder = CountVectorizer(analyzer=_tokens, binary=True, dtype=np.float32)
    rows = normalize(encoder.fit_transform(ref + new))
    base = rows[: len(ref)].T.tocsr()
    result = []
    for i in range(0, len(new), chunk):
        scores = rows[len(ref) + i : len(ref) + i + chunk] @ base
        result.extend(np.asarray(scores.max(axis=1).toarray()).ravel().clip(0, 1))
    return dict(zip(new, result))


def labels(root, part, people):
    """0 is no observed commitment. Exact matches use the original string."""
    if part not in (PREFIX[-1], *FINALS):
        raise ValueError("Compare later periods with the training years")
    personal = {}
    available = {}
    observed = set()
    for pid in people:
        personal[pid] = set()
        for year in PREFIX[:2]:
            with np.load(corpus(root, pid, year) / "stream.npz", allow_pickle=False) as z:
                personal[pid].update(messages(z)[1])
        with np.load(corpus(root, pid, part) / "stream.npz", allow_pickle=False) as z:
            available[pid] = messages(z)
            observed.update(available[pid][1])
    training = set().union(*personal.values())
    nearest = maximum_overlap(training, observed - training)
    codes = np.zeros((len(people), HOURS[part]), np.int8)
    for i, pid in enumerate(people):
        hours, words = available[pid]
        for h, s in zip(hours, words):
            if s in personal[pid]:
                code = 1
            elif s in training:
                code = 2
            elif nearest[s] >= MIN_SIMILARITY - 1e-6:
                code = 3
            else:
                code = 4
            codes[i, h] = code
    return codes


def report(root, part, people):
    groups = labels(root, part, people)
    rows = []
    for pid, series in [*zip(people, groups), ("all", groups.ravel())]:
        counts = np.bincount(series, minlength=len(NAMES))
        total = int(counts[1:].sum())
        rows.append(
            dict(
                period=part,
                person=pid,
                observed=total,
                **dict(zip(NAMES, counts.tolist())),
                less_similar_fraction=counts[4] / total if total else None,
            )
        )
    path = root / "checks" / ("final" if part in FINALS else "prefix")
    path.mkdir(exist_ok=True, parents=True)
    dump_csv(path / ("overlap-" + part + ".csv"), rows)
    print(rows[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.final:
        from .inference import _verify_archive

        _verify_archive(args.root)
    for part in FINALS if args.final else (PREFIX[-1],):
        report(args.root, part, PEOPLE)


if __name__ == "__main__":
    main()
