from pathlib import Path

from src.analyze_dataset import analyze_dataset
from src.train import ROOT


def test_dataset_is_balanced_and_has_no_train_test_duplicates(tmp_path: Path) -> None:
    report = tmp_path / "dataset_diagnostics.md"
    diagnostics = analyze_dataset(
        ROOT / "data" / "train.jsonl",
        ROOT / "data" / "test.jsonl",
        report,
    )

    assert diagnostics["train_size"] == 320
    assert diagnostics["test_size"] == 80
    assert set(diagnostics["train_counts"].values()) == {40}
    assert set(diagnostics["test_counts"].values()) == {10}
    assert diagnostics["duplicate_count"] == 0
    assert diagnostics["too_few_labels"] == []
    assert report.exists()
