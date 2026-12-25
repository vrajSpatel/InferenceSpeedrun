import argparse
from pathlib import Path

from app.backends import load_backend
from app.config import STAGES, get_stage
from scripts.csv_files import read_csv, write_csv
from scripts.data import load_split

RESULTS_DIR = Path("results/accuracy")
SUMMARY_FILE = RESULTS_DIR / "summary.csv"


def predict_validation(stage_name: str) -> list[dict]:
    stage = get_stage(stage_name)
    sentences, targets = load_split("validation")
    backend = load_backend(stage)
    predictions = []
    for start in range(0, len(sentences), stage.batch_items):
        predictions += backend.predict(sentences[start : start + stage.batch_items])
    return [
        {"index": i, "target": target, "label": p.label, "score": f"{p.score:.6f}"}
        for i, (target, p) in enumerate(zip(targets, predictions, strict=True))
    ]


def summarize() -> list[dict]:
    results = {
        stage: read_csv(RESULTS_DIR / f"{stage}.csv")
        for stage in STAGES
        if (RESULTS_DIR / f"{stage}.csv").exists()
    }
    baseline = [row["label"] for row in results["baseline"]]
    summary = []
    for stage, rows in results.items():
        correct = sum((row["label"] == "POSITIVE") == (row["target"] == "1") for row in rows)
        summary.append(
            {
                "stage": stage,
                "correct": correct,
                "total": len(rows),
                "accuracy": round(correct / len(rows), 4),
                "labels_changed": sum(
                    row["label"] != label for row, label in zip(rows, baseline, strict=True)
                ),
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Check accuracy on the SST-2 validation set")
    parser.add_argument("--stage", choices=STAGES, nargs="+", default=list(STAGES))
    args = parser.parse_args()

    for stage in args.stage:
        write_csv(RESULTS_DIR / f"{stage}.csv", predict_validation(stage))
    summary = summarize()
    write_csv(SUMMARY_FILE, summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
