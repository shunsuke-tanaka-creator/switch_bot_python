import unittest
from datetime import datetime, timedelta

import numpy as np

from research.weather_mood import CLASSES, examples, fit, predict


class WeatherTest(unittest.TestCase):
    def test_four_classes(self):
        samples = list(zip(np.eye(4), range(4)))
        head, report = fit(samples * 3, samples)
        self.assertEqual(report["accuracy"], 1)
        for x, i in samples:
            result = predict(head, x)
            self.assertEqual(result["label"], CLASSES[i])
            self.assertAlmostEqual(sum(result["scores"].values()), 1)
        for tr, va in [(samples * 2, samples), (samples[:3] * 4, samples), (samples * 3, samples[:2])]:
            self.assertIsNone(fit(tr, va)[0])

    def test_cutoffs(self):
        at = datetime(2026, 12, 10)
        day = timedelta(days=1)
        def row(n, delay=0):
            t = at - n * day
            return dict(kind="research_event", at=t, payload=dict(
                kind="weather_mood", received_at=t + delay * day, payload=dict(weather="sad")))
        rows = [row(5), row(5, 1), row(3), row(3, 1), row(2), row(29)]
        self.assertEqual(list(examples(rows, at, at-4*day, at-2*day, lambda x: x)),
                         [("", at-5*day, 2, True), ("", at-3*day, 2, False)])
