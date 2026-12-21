"""One hierarchy, two open-set metric spaces, and current/daily scale heads.

The legacy classifier remains available in model.py, but is NOT a submodule of
this model. Context task IDs are optional pairwise supervision, not 24 classes.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as fn
from .data import BASE, F, TEXT_DIM
from .model import HierarchicalLSTM

VERSION = "life-discovery-v1"

GAP_BINS = 12
# Only fresh keyboard coverage or a fresh door observation establishes continuity.
COVERAGE_BITS = tuple(len(BASE) + BASE.index(k) for k in ("key_count", "door_open", "room_open"))


def continuity_starts(batch):
    """Drop state through the last run of 12 unobserved five-minute bins in each day."""
    x, lengths = batch["x"], batch["lengths"]
    width = x.size(-2)
    steps = torch.arange(width, device=x.device)
    valid = steps < lengths.unsqueeze(-1)
    observed = x[..., list(COVERAGE_BITS)].bool().any(dim=-1) & valid
    elapsed = valid.flatten(-2).long().cumsum(dim=-1)
    last = torch.where(observed.flatten(-2), elapsed, 0).cummax(dim=-1).values
    reset = (valid.flatten(-2) & (elapsed - last >= GAP_BINS)).reshape_as(valid)
    micro_start = torch.where(reset, steps + 1, 0).amax(dim=-1)
    unit = torch.arange(lengths.size(-1), device=x.device)
    # A partial unit after the last reset has a usable suffix; a finished one does not.
    after_reset = unit + (micro_start == lengths).long()
    meso_start = torch.where(micro_start > 0, after_reset, 0).amax(dim=-1)
    return micro_start, meso_start


class DiscoveryModel(nn.Module):
    def __init__(self, hidden: int = 48, embedding_dim: int = 32, micro_chunk=0, meso_chunk=0,
                 personal_history=False):
        super().__init__()
        if hidden < 1 or embedding_dim < 2:
            raise ValueError("Invalid model dimensions")
        self.settings = dict(hidden=hidden, embedding_dim=embedding_dim)
        if (type(micro_chunk) is not int or type(meso_chunk) is not int
                or not (0 <= micro_chunk <= 12 and 0 <= meso_chunk <= 48)
                or bool(micro_chunk) != bool(meso_chunk)):
            raise ValueError("Use two positive chunk lengths (Micro <= 12, Meso <= 48), or two zeros")
        self.chunk_sizes = (micro_chunk, meso_chunk) if micro_chunk else None
        if self.chunk_sizes:
            self.settings.update(micro_chunk=micro_chunk, meso_chunk=meso_chunk)
        self.encoder = HierarchicalLSTM(hidden=hidden, adaptation=False)
        # 追加: 旧分類器・旧個人化層を取り外し、尺度用の履歴は融合後に適用する。
        del self.encoder.activity
        del self.encoder.personal
        self.place = nn.Linear(hidden, embedding_dim)
        self.behavior = nn.Linear(hidden, embedding_dim)
        self.next_observation = nn.Linear(embedding_dim * 2, F)
        self.reconstruction = nn.Linear(hidden, F)
        # 追加: 旧checkpointはこの設定・重みを持たず、従来の構成で厳密にロードする。
        if personal_history:
            self.settings["personal_history"] = True
            self.scale_history = nn.Linear(40, hidden, bias=False)

    def conditioned(self, representation, features):
        # 追加: 各群の5平均を中立値3で中心化し、5マスクと対にする。全欠測なら加算はゼロ。
        groups = features.reshape(-1, 4, 10)
        mask = groups[:, :, 5:]
        centered = torch.cat(((groups[:, :, :5] - 3) * mask, mask), dim=-1)
        return representation + self.scale_history(centered.flatten(1))

    def forward(self, batch, *, representation_only=False):
        starts = batch.get("continuity_starts")
        if self.chunk_sizes and starts is None:
            starts = continuity_starts(batch)
        encoded = self.encoder.representations(batch, chunk_sizes=self.chunk_sizes, starts=starts)
        h, day = encoded["current"], encoded["daily"]
        if representation_only:
            return h
        place = fn.normalize(torch.tanh(self.place(h)), dim=-1)
        behavior = fn.normalize(torch.tanh(self.behavior(h)), dim=-1)
        # 追加: Place/Behavior・再構成は観測表現のまま、尺度ごとの融合表現へ加算する。
        current = h
        if self.settings.get("personal_history"):
            current = self.conditioned(h, batch["personal"])
            day = self.conditioned(day, batch["personal_daily"])
        return dict(
            place=place, behavior=behavior,
            current=1 + 4 * torch.sigmoid(self.encoder.current(current)),
            daily=1 + 4 * torch.sigmoid(self.encoder.daily(day)),
            next=self.next_observation(torch.cat((place, behavior), dim=-1)),
            reconstruction=self.reconstruction(h),
        )


def last_observation(batch):
    index = torch.arange(len(batch["x"]), device=batch["x"].device)
    day = batch["days"].long() - 1
    unit = batch["units"][index, day].long() - 1
    step = batch["lengths"][index, day, unit].long() - 1
    return index, day, unit, step


def observation_mask(target):
    n = len(BASE)
    mask = torch.zeros_like(target)
    mask[..., :n] = target[..., n:2*n]
    for i, name in enumerate(BASE):
        if name.endswith(("_sin", "_cos")) or name in (
            "elapsed", "heartbeat_age", "collection_enabled"
        ):
            mask[..., i] = 0
    mask[..., -TEXT_DIM:] = target[..., n + BASE.index("text_chars")].unsqueeze(-1)
    return mask


def masked_input(batch, probability=0.2, generator=None):
    """Mask observed values AND presence; mask text as one block, not 32 labels."""
    if not 0 < probability <= 1:
        raise ValueError("mask probability must be in (0, 1]")
    result = dict(batch, x=batch["x"].clone())
    idx = last_observation(batch)
    target = batch["x"][idx].clone()
    present = observation_mask(target).bool()
    n = len(BASE)
    selected = torch.zeros_like(present)
    selected[:, :n] = present[:, :n] & (
        torch.rand((len(target), n), device=target.device, generator=generator) < probability
    )
    text = present[:, -TEXT_DIM] & (
        torch.rand(len(target), device=target.device, generator=generator) < probability
    )
    selected[:, -TEXT_DIM:] = text.unsqueeze(-1)
    masked = target.masked_fill(selected, 0)
    masked[:, n:2*n] = masked[:, n:2*n].masked_fill(selected[:, :n], 0)
    # text_chars is also a presence indicator of the text block.
    for j in (BASE.index("text_chars"), n + BASE.index("text_chars")):
        masked[text, j] = 0
    result["x"][idx] = masked
    return result, target, selected.to(target.dtype)


def masked_mse(prediction, target, mask):
    valid = mask.bool() & torch.isfinite(target)
    safe = torch.where(valid, target, torch.zeros_like(target))
    return ((prediction - safe).square() * valid).sum() / valid.sum().clamp_min(1)


def identity_loss(vectors, identities):
    """Pairs from independent, explicit context confirmations only."""
    terms = []
    for i in range(len(identities)):
        for j in range(i):
            if identities[i] is None or identities[j] is None:
                continue
            similarity = (vectors[i] * vectors[j]).sum()
            terms.append(1 - similarity if identities[i] == identities[j]
                         else fn.relu(similarity - 0.3))
    return torch.stack(terms).mean() if terms else vectors.sum() * 0


def variance_loss(vectors):
    # Collapse deterrent, not a guarantee that the axes are disentangled.
    if len(vectors) < 2:
        return vectors.sum() * 0
    return fn.relu(0.05 - torch.sqrt(vectors.var(0, unbiased=False) + 1e-4)).mean()
