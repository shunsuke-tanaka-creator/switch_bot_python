"""The copy used for distribution adds exactly the standalone review manual."""

from experiments.anormal_1101.cohort.__main__ import stage
from experiments.anormal_1101.cohort.publish import review_stage
from experiments.anormal_1101.common import HERE, digest


def test_only_extra_release_file_is_the_guide(tmp_path):
    def inventory(folder):
        return {
            p.relative_to(folder).as_posix(): digest(p)
            for p in folder.rglob("*")
            if p.is_file()
        }

    (tmp_path / "original").mkdir()
    (tmp_path / "release").mkdir()
    original = inventory(stage(tmp_path / "original"))
    release = inventory(review_stage(tmp_path / "release"))
    assert release == {
        **original,
        "cohort/REVIEW.md": digest(HERE / "cohort/REVIEW.md"),
    }
