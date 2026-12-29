"""Keep the chapter insert tied to the checked, machine-generated result tables."""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TABLES = ROOT / "reports" / "evaluation"


def test_chapter_insert_retains_all_generated_tables_and_resolves_references():
    section = (DOCS / "thesis-1101.tex").read_text(encoding="utf-8")
    source = (TABLES / "results-1101.tex").read_text(encoding="utf-8")

    def table_blocks(text):
        return re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, re.DOTALL)

    blocks = table_blocks(source)
    assert len(blocks) == 5
    # The chapter discusses latency before the auxiliary tasks.
    assert sorted(table_blocks(section)) == sorted(blocks)
    assert "@@" not in section and "??" not in section
    assert r"\setcounter" not in section
    labels = re.findall(r"\\label\{(.*?)\}", section)
    references = set(re.findall(r"\\ref\{(.*?)\}", section))
    assert len(labels) == len(set(labels))
    assert references - set(labels) == {"chap:model"}
    assert {k for k in labels if k.startswith(("tab:", "fig:"))} <= references
    stems = re.findall(r"\\anormalfigroot/([\w-]+)\}", section)
    assert stems == ["participants", "transitions", "ablations"]
    for stem in stems:
        assert (ROOT / "reports" / "figures" / f"{stem}.png").is_file()
    bibliography = (DOCS / "related.bib").read_text(encoding="utf-8")
    cited = set(re.findall(r"\\autocite\{([^}]+)\}", section))
    assert cited
    assert cited <= set(re.findall(r"@\w+\{([^,]+),", bibliography))


def test_supplement_uses_unrounded_keyboard_contrast():
    with (TABLES / "keyboard-aligned" / "intervals.csv").open(encoding="utf-8", newline="") as f:
        (result,) = (
            row for row in csv.DictReader(f)
            if (row["stage"], row["scope"], row["contrast"]) == ("retrain", "macro", "independent-best")
        )
    delta, lo, hi = [f"{float(result[k]) * 100:+.2f}".replace("-", "−") for k in ("estimate", "lo", "hi")]
    text = (DOCS / "supplement-results.md").read_text(encoding="utf-8")
    assert f"最良対照との差は{delta}ポイント（95%区間{lo}〜{hi}）" in text
