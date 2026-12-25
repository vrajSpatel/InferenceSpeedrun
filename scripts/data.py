import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from app.config import DATASET_ID, DATASET_REVISION

TRAFFIC_FILE = Path("data/traffic.txt")
TRAFFIC_SIZE = 20_000
SEED = 7


def load_split(split: str) -> tuple[list[str], list[int]]:
    path = hf_hub_download(
        DATASET_ID,
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    table = pq.read_table(path, columns=["sentence", "label"])
    sentences = [sentence.strip() for sentence in table["sentence"].to_pylist()]
    return sentences, table["label"].to_pylist()


def match_lengths(pool: list[str], reference: list[str], size: int, seed: int) -> list[str]:
    """Pick unique sentences from pool whose word counts follow the reference sentences."""
    rng = random.Random(seed)
    by_length = defaultdict(list)
    for sentence in sorted(set(pool)):
        by_length[len(sentence.split())].append(sentence)
    for sentences in by_length.values():
        rng.shuffle(sentences)

    lengths = [len(sentence.split()) for sentence in reference]
    picked = []
    for _ in range(size):
        if not by_length:
            raise ValueError(f"Only {len(picked)} unique sentences available, wanted {size}")
        target = rng.choice(lengths)
        closest = min(by_length, key=lambda length: abs(length - target))
        picked.append(by_length[closest].pop())
        if not by_length[closest]:
            del by_length[closest]
    return picked


def main():
    train, _ = load_split("train")
    validation, _ = load_split("validation")
    traffic = match_lengths(train, validation, TRAFFIC_SIZE, SEED)
    TRAFFIC_FILE.parent.mkdir(exist_ok=True)
    TRAFFIC_FILE.write_text("\n".join(traffic) + "\n", encoding="utf-8", newline="\n")

    def mean_words(sentences):
        return sum(len(s.split()) for s in sentences) / len(sentences)

    print(f"Wrote {len(traffic)} sentences to {TRAFFIC_FILE}")
    print(f"Mean words: traffic {mean_words(traffic):.1f}, validation {mean_words(validation):.1f}")


if __name__ == "__main__":
    main()
