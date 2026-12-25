import argparse
import csv
from pathlib import Path

from app.backends import load_backend
from app.config import STAGES, get_stage
from scripts.data import load_split

RESULTS_DIR = Path("results/accuracy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, default="baseline")
    args = parser.parse_args()

    sentences, targets = load_split("validation")
    backend = load_backend(get_stage(args.stage))
    predictions = [backend.predict([sentence])[0] for sentence in sentences]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.stage}.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["index", "target", "label", "score"])
        for i, (target, p) in enumerate(zip(targets, predictions, strict=True)):
            writer.writerow([i, target, p.label, f"{p.score:.6f}"])

    correct = sum(
        (p.label == "POSITIVE") == bool(target)
        for p, target in zip(predictions, targets, strict=True)
    )
    print(f"{args.stage}: {correct}/{len(targets)} correct, {correct / len(targets):.2%}")

    baseline = RESULTS_DIR / "baseline.csv"
    if args.stage != "baseline" and baseline.exists():
        with baseline.open(encoding="utf-8") as file:
            baseline_labels = [row["label"] for row in csv.DictReader(file)]
        flipped = sum(
            p.label != label for p, label in zip(predictions, baseline_labels, strict=True)
        )
        print(f"{flipped} labels differ from the baseline")


if __name__ == "__main__":
    main()
