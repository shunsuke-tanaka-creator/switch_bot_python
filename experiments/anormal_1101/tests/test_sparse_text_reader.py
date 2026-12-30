"""Check the readout in isolation and run the frozen launcher on small synthetic batches."""

import importlib
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import network, trial
from experiments.anormal_1101.common import HERE, read_json
from experiments.anormal_1101.sparse_text import PLAN, model
from experiments.anormal_1101.sparse_text.__main__ import PACKAGE, stage
from experiments.anormal_1101.tests.test_cohort_training import Tiny, small_data


def build(method, view, reader):
    trial.seed_all(37)
    source = Tiny(view == "clock")
    arch, _, _ = trial.materialize_config(read_json(HERE / "recipes/r39.json"), method)
    net = model.build(arch, source.day_counts, view, reader)
    batch = network.torch_batch(source.input(source.positions("train").ravel()[:12]))
    return net, batch


@pytest.mark.parametrize("method", network.NEURAL)
@pytest.mark.parametrize("view", PLAN["inputs"])
def test_same_initial_outputs_draws_and_cost(method, view):
    info = []
    outputs = []
    starts = []
    for reader in PLAN["neural"]:
        net, batch = build(method, view, reader)
        info.append(model.describe(net, (12, 24, 28), view))
        if reader != "original":
            starts.append(net.attention.state_dict())
        outputs.append((net.train()(batch), torch.get_rng_state()))
    assert info[1] == info[2]
    assert (
        info[1]["parameters"] - info[0]["parameters"]
        == info[1]["attention_parameters"]
        == 3 * (2 * 32 * 8 + 3 * 8 + 32 * 32)
    )
    assert (
        info[1]["encoder_mac"] - info[0]["encoder_mac"] == info[1]["attention_mac"] > 0
    )
    for key, w in starts[0].items():
        assert torch.equal(starts[1][key], w)
    for output, rand in outputs[1:]:
        assert torch.equal(rand, outputs[0][1])
        assert output.keys() == outputs[0][0].keys()
        for key, v in output.items():
            torch.testing.assert_close(v, outputs[0][0][key], rtol=0, atol=0)


@pytest.mark.parametrize("reader", ["within", "cross"])
@pytest.mark.parametrize("level", range(3))
def test_query_only_uses_the_expected_endpoints(reader, level):
    net, _ = build("independent", "pooled", reader)
    streams = [torch.randn(4, k, 32, requires_grad=True) for k in (12, 24, 28)]
    weights = net.read(streams, weights=True)[level]
    torch.testing.assert_close(weights.sum(1), torch.ones(4))
    weights[0, 1].backward()
    for k, z in enumerate(streams):
        if k == level:
            assert z.grad is not None and z.grad[0].abs().sum() > 0
        elif reader == "within":
            assert z.grad is None or not z.grad.any()
        else:
            assert z.grad[0, -1].abs().sum() > 0 and not z.grad[0, :-1].any()
        if z.grad is not None:
            assert not z.grad[1:].any()


def test_reader_can_train_and_read_nonterminal_states():
    net, batch = build("independent", "clock", "cross")
    net.eval()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    net(batch)["logits"].sum().backward()
    for mod in net.attention:
        assert mod.adjust.weight.grad.abs().sum() > 0
        assert not mod.age.grad.any()
    optimizer.step()
    optimizer.zero_grad()
    net(batch)["logits"].sum().backward()
    for mod in net.attention:
        assert mod.age.grad.abs().sum() > 0 and mod.query.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="daily path"):
        net.encode(
            batch["x"],
            batch["person"],
            batch["phase"],
            batch["signals"],
            trace_day=True,
        )


def test_history_of_one_point_has_zero_residual():
    pool = model.Pool(16, 8)
    with torch.no_grad():
        pool.adjust.weight.fill_(1)
    seq = torch.randn(8, 1, 16)
    assert not pool(seq, torch.randn(8, 16)).any()


@pytest.fixture
def staged(tmp_path, monkeypatch):
    stage(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    loaded = set(sys.modules)
    try:
        yield tuple(
            importlib.import_module(f"{PACKAGE}.cohort.{name}")
            for name in ("training", "study", "contrasts", "data", "model")
        )
    finally:
        for k in set(sys.modules) - loaded:
            if k == PACKAGE or k.startswith(PACKAGE + "."):
                del sys.modules[k]


def test_staged_u1_paths_and_all_registered_comparisons(staged, tmp_path):
    training, study, contrasts, data, _ = staged
    root = tmp_path / "new"
    data.register(root)
    assert read_json(root / "registered.json")["version"] == PLAN["version"]
    with pytest.raises(FileNotFoundError):
        data.verify(root, final=True)
    tasks = list(training.roster())
    assert len(set(tasks)) == 132
    assert all(sum(k[0] == m for k in tasks) == 42 for m in network.NEURAL)
    assert {k[2] for k in tasks if k[0] != "weekday"} == set(PLAN["neural"])
    winners = {m: [v, o] for m, v, o, _ in tasks}
    matrix = {
        (part, cond, m, v, o): 0.1
        for part, conditions in PLAN["conditions"].items()
        for cond in conditions
        for m, v, o, _ in tasks
    }
    changes = list(contrasts.changes(matrix, winners))
    assert len(changes) == 86
    assert {r[3] for r in changes if r[1] == "objective"} == {
        "cross-within",
        "cross-original",
        "within-original",
    }
    assert all(r[-1] == 0 for r in changes)
    with pytest.raises(FileNotFoundError):
        study.inventory(root, "wrong", weights=False)


def test_small_staged_training_resume_and_reject_different_draws(staged, tmp_path):
    training, study, _, _, reader = staged
    y = small_data()
    proofs = {}
    for view in PLAN["inputs"]:
        bank = Tiny(view == "clock")
        bank.windows = reader.Windows(**asdict(bank.windows))
        for objective in PLAN["neural"]:
            key = ("shared", view, objective, 37)
            spec = training.specification(key, "miniature")
            spec["fit"].update(epochs=2, batch=32)
            spec["windows"] = asdict(bank.windows)
            dest = training.dest(tmp_path, key)
            dest.mkdir(parents=True)
            result = training.neural(dest, bank, y, y["y"], spec)
            assert result["local_parameters"] == 0 and result["local_weight"] is None
            study.matched(tmp_path, key, result, proofs)
            assert len(proofs) == (
                1 if view == "pooled" and objective == "original" else 2
            )
            if objective == "cross":
                replay = training.neural(dest, bank, y, y["y"], spec)
                assert result["sha256"] == replay["sha256"]
                net, windows, cut = reader.load(dest / "best.pt")
                assert (
                    net.kind == "cross" and not net.training and windows == bank.windows
                )
                np.testing.assert_array_equal(cut, result["threshold"])
                with pytest.raises(ValueError, match="initial attention"):
                    study.matched(
                        tmp_path,
                        key,
                        {**result, "attention_initial": "different"},
                        proofs,
                    )
                with pytest.raises(ValueError, match="initialization"):
                    study.matched(
                        tmp_path, key, {**result, "initial": "different"}, proofs
                    )


@pytest.mark.parametrize("length,expected", [(27, ""), (28, "0.5")])
def test_sparse_language_statistics_preserve_empty_denom(
    staged, tmp_path, monkeypatch, length, expected
):
    import csv
    from collections import Counter

    audit = importlib.import_module(f"{PACKAGE}.audit")
    output = tmp_path / "checks" / "prefix"
    word = "あ" * length
    monkeypatch.setattr(
        audit, "observations", lambda *_: ([], [{"episodes": 1}], Counter({word: 2}))
    )
    monkeypatch.setattr(audit, "sample_for_review", lambda *_: None)
    columns = dict.fromkeys([clock + "_fraction" for clock in audit.CLOCK], 0.1)
    monkeypatch.setattr(
        audit,
        "bucket_statistics",
        lambda _: [
            {"group": g, **columns}
            for g in ("person", "pattern", "month")
            for _ in range(2)
        ],
    )
    audit.audit(tmp_path)
    with (output / "text_stats.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 36
    assert {r["unique_over_27"] for r in rows} == {expected}
    assert read_json(output / "balance.json")["long_message_distinct"] in (
        (None,) if not expected else (1 / 72,)
    )
