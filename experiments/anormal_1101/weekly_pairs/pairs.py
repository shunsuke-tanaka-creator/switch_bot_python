"""Matched training pairs. Only the loss, never the input sampler, sees targets."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..windows import unpack

WEEK = 168
RULES = ("repeat", "local", "unmatched", "matched")
STRENGTH = 0.25


@dataclass(frozen=True)
class Block:
    codes: np.ndarray
    left: np.ndarray
    right: np.ndarray
    shuffled: np.ndarray


def batches(codes, seed, epoch, size=256):
    """A fresh perfect matching inside each weekly slot, except one odd leftover.

    Global shuffling preserves the two adjacent positions in a pair. The second
    mapping only rotates eligible right indices inside a batch. The training
    examples themselves are identical in every condition.
    """
    if size < 4 or size % 2 or codes.ndim != 2 or codes.size % 2:
        raise ValueError("Even number of observations and even batch size required")
    person, hour = unpack(codes)
    if (
        not np.all(np.diff(hour, axis=1) == 1)
        or not np.all(hour[0] == hour)
        or not np.all(person == np.arange(len(codes))[:, None])
    ):
        raise ValueError("Expected aligned contiguous personal training hours")
    rng = np.random.default_rng([seed, epoch, 60429])
    width, odd = divmod(codes.shape[1], WEEK)
    if width < 2 or width % 2 or odd % 2:
        raise ValueError("Expected an even number of full weeks and pairable leftovers")
    # The first slots have one more instance, with no preference for which
    # week becomes the unused instance in that group.
    full = width * WEEK
    x = codes[:, :full].reshape(len(codes), width, WEEK).transpose(0, 2, 1)
    if odd:
        left = np.concatenate((x[:, :odd], codes[:, full:, None]), axis=-1)
        left = rng.permuted(left, axis=2)
        spare = left[:, :, -1].reshape(-1, 2)
        matched = np.concatenate(
            (left[:, :, :-1], rng.permuted(x[:, odd:], axis=2)), axis=1
        )
        pairs = np.vstack((matched.reshape(-1, 2), spare))
    else:
        pairs = rng.permuted(x, axis=2).reshape(-1, 2)
    n_pairs = len(codes) * full // 2
    order = rng.permutation(len(pairs))
    for start in range(0, len(order), size // 2):
        group = order[start : start + size // 2]
        indexes = 2 * np.flatnonzero(group < n_pairs)
        if len(indexes) < 2:
            raise ValueError("Not enough pairs for the rotated control")
        offset = int(rng.integers(1, len(indexes)))
        yield Block(
            pairs[group].ravel(), indexes, indexes + 1, np.roll(indexes + 1, offset)
        )


def rank(scores, truth, left, right):
    """One vote per discordant pair in each horizon. Empty horizons contribute zero."""
    sign = truth[left].float() - truth[right].float()
    active = sign.ne(0)
    count = active.sum(0)
    margin = sign * (scores[left] - scores[right])
    total = (F.softplus(-margin) * active).sum(0)
    return (total / count.clamp_min(1)).mean(), count


def extra(rule, taps, matrix, truth, weights, block):
    """The temporary readout matrix has one trainable row for each horizon."""
    if (
        rule not in RULES
        or taps.shape[1:] != matrix.shape
        or len(taps) != len(block.codes)
    ):
        raise ValueError("Unexpected auxiliary design")
    score = (taps * matrix).sum(-1)
    right = block.shuffled if rule == "unmatched" else block.right
    if rule == "repeat":
        loss = score.new_zeros(())
    elif rule == "local":
        loss = F.binary_cross_entropy_with_logits(
            score, truth.float(), pos_weight=weights
        )
    else:
        return rank(score, truth, block.left, right)
    return loss, torch.zeros(3, dtype=torch.long)
