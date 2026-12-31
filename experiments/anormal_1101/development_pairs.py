"""Paired treatment contrasts for T1 and W1 on the original development split."""

import numpy as np

from . import uncertainty
from .common import CLOCK
from .network import MODES


def paired_effects(blocks, pairs, interaction):
    """Inherit a single participant/seed draw plan for each treatment and model.

    blocks must contain equal arrays of daily counts in the same order.
    Each pair is (treatment, reference). Add the independent vs shared
    difference of differences only for the registered interaction.
    """
    if (
        interaction not in pairs
        or len(set(pairs)) != len(pairs)
        or {k for pair in pairs for k in pair} != set(blocks)
        or len({v.shape for v in blocks.values()}) != 1
    ):
        raise ValueError("Unpaired contrasts or missing conditions")

    def summarize_diff(name, contrast, values, draws):
        # The first is [seed, horizon], the second is [replicate, horizon].
        for i, label in enumerate((*CLOCK, "macro")):
            v, d = [x[:, i] if label != "macro" else x.mean(1) for x in (values, draws)]
            yield {
                "setting": name,
                "scope": label,
                "contrast": contrast,
                "estimate": float(v.mean()),
                "seeds": 1 if contrast == "weekday" else len(v),
                "seed_sd": None if contrast == "weekday" else float(v.std(ddof=1)),
                **uncertainty.percentile(d),
            }

    est, boot = {}, {}
    for rule in blocks:
        x = blocks[rule]
        yield from ({"setting": rule, **r} for r in uncertainty.comparisons(x))
        est[rule] = uncertainty.f1_values(x.sum(3)).mean(2)
        boot[rule] = np.moveaxis(uncertainty.bootstrap(x)[1], 1, 0)
    for high, low in pairs:
        name = f"{high}-{low}"
        delta = est[high] - est[low]
        resamples = boot[high] - boot[low]
        for i, method in enumerate(MODES):
            yield from summarize_diff(name, method, delta[i], resamples[i])
        if (high, low) == interaction:
            i, j = MODES.index("independent"), MODES.index("shared")
            yield from summarize_diff(
                name,
                "independent-shared",
                delta[i] - delta[j],
                resamples[i] - resamples[j],
            )
