import base64
import json
import zipfile
from itertools import chain

import numpy as np
import pytest

from experiments.anormal_1101 import release, timeline

RULES = {
    "participants": ["1101", "1102"],
    "locked_seeds": [37, 73],
    "horizons": ["short", "medium", "long"],
}


def series():
    y = np.zeros((2, 184 * 24, 3), bool)
    y[1, [0, 2, 7, 8, 10, -1], 2] = True
    y[0, 15:17, 1] = True
    y[0, -8, 0] = True
    alarms = np.zeros((7, *y.shape), bool)
    alarms[3, 1, :, 2] = y[1, :, 2]
    alarms[1] = y
    return {
        "method": [
            "shared",
            "independent",
            "weekday",
            "single",
            "single",
            "independent",
            "shared",
        ],
        "variant": ["r03", "r10", "r49", "r17", "r17", "r10", "r03"],
        "seed": [73, 73, 0, 37, 73, 37, 37],
        "participants": RULES["participants"],
        "horizons": RULES["horizons"],
        "truth": y,
        "fired": alarms,
    }


def test_viewer_bit_order_and_macro_match_the_hourly_panel(tmp_path):
    archive = tmp_path / "dev.npz"
    s = series()
    np.savez(archive, **s)
    p = timeline.panel(archive, RULES, development=True)
    assert p["versions"] == ["r17", "r03", "r10", "r49"]
    assert p["scope"] == "開発期間"
    assert p["start"] == "2033-07-01"
    assert p["days"] == 184
    assert p["seeds"] == [37, 73]
    np.testing.assert_allclose(p["macro"], [1 / 12, 0, 3 / 12, 0])
    assert [len(rows) for rows in p["flags"]] == [2, 2, 2, 1]
    for raw, y in [(p["truth"], s["truth"])] + [
        (raw, s["fired"][idx])
        for raw, idx in zip(
            chain.from_iterable(p["flags"]), (3, 4, 6, 0, 5, 1, 2), strict=True
        )
    ]:
        bits = np.unpackbits(
            np.frombuffer(base64.b64decode(raw), np.uint8), bitorder="little"
        )
        np.testing.assert_array_equal(bits.reshape(2, 3, -1).transpose(0, 2, 1), y)
    page = timeline.render(p)
    assert "@@PANEL@@" not in page
    assert json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0]) == p
    assert "default-src 'none'" in page
    assert "fetch(" not in page
    with pytest.raises(ValueError, match="Incorrect hourly"):
        timeline.panel(archive, RULES)


@pytest.mark.parametrize("problem", ["mix", "invalid", "missing", "nonbinary", "seed"])
def test_viewer_rejects_mixed_settings_and_invalid_hourly_panels(tmp_path, problem):
    s = series()
    if problem == "mix":
        s["variant"][1] = "r12"
    if problem == "invalid":
        s["variant"][2] = "unknown"
    if problem == "missing":
        s["seed"][0] = 37
    if problem == "nonbinary":
        s["truth"] = s["truth"].astype(float)
    if problem == "seed":
        s["seed"] = np.array(s["seed"], float)
    archive = tmp_path / "dev.npz"
    np.savez(archive, **s)
    with pytest.raises(ValueError):
        timeline.panel(archive, RULES, development=True)


def test_review_contains_standalone_page_and_preserves_existing_files(
    tmp_path, monkeypatch
):
    page = timeline.render({"name": "</script>"})
    assert r"\u003c/script>" in page
    monkeypatch.setattr(timeline, "final_view", lambda folder: page)
    path = tmp_path / "review.zip"
    assert release.write_review(path, {}, tmp_path) == 1
    with zipfile.ZipFile(path) as bundle:
        assert bundle.read("review/timeline.html").decode() == page
    release.write_review(path, {}, tmp_path)
    dest = tmp_path / "review.html"
    timeline.save(dest, page)
    timeline.save(dest, page)
    with pytest.raises(FileExistsError):
        timeline.save(dest, "modified")
    assert dest.read_text() == page
