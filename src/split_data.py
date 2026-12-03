"""
Create and load a fixed, stratified 70 / 15 / 15 train / validation / test split.

Why this exists:
  V0/V1 used an 80/20 split and explored router cutoffs on the test set.
  From V2/V3 onward, all scripts load indices from data/split_indices.json so:
    - train (70%) fits models
    - val   (15%) calibrates/tunes thresholds, prompts, and rules
    - test  (15%) stays untouched until final evaluation

Run directly to generate data/split_indices.json:
    python src/split_data.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from v0_baseline import (  # noqa: E402
    BINARY_DEFINITION,
    DATA_PATH,
    SEED,
    load_data,
    make_binary_label,
)

SPLIT_PATH = DATA_PATH.parent / "split_indices.json"
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def create_splits(save: bool = True) -> dict:
    """Build deterministic 70/15/15 stratified indices and optionally save them."""
    texts, labels = load_data()
    y = make_binary_label(labels)
    all_idx = pd.Series(texts.index.values)

    train_idx, temp_idx, _, y_temp = train_test_split(
        all_idx,
        y,
        test_size=(VAL_FRAC + TEST_FRAC),
        random_state=SEED,
        stratify=y,
    )
    rel_test = TEST_FRAC / (VAL_FRAC + TEST_FRAC)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        random_state=SEED,
        stratify=y_temp,
    )

    payload = {
        "seed": SEED,
        "binary_definition": BINARY_DEFINITION,
        "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
        "counts": {
            "total": int(len(y)),
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "toxic_counts": {
            "train": int(y.iloc[train_idx.values].sum()),
            "val": int(y.iloc[val_idx.values].sum()),
            "test": int(y.iloc[test_idx.values].sum()),
        },
        "train": [int(i) for i in sorted(train_idx.tolist())],
        "val": [int(i) for i in sorted(val_idx.tolist())],
        "test": [int(i) for i in sorted(test_idx.tolist())],
    }

    if save:
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_PATH.write_text(json.dumps(payload))
    return payload


def load_splits() -> tuple[pd.Series, pd.Series, dict]:
    """Return (texts, binary_y, split_dict), generating split_indices.json if missing."""
    texts, labels = load_data()
    y = make_binary_label(labels)
    if not SPLIT_PATH.exists():
        splits = create_splits(save=True)
    else:
        splits = json.loads(SPLIT_PATH.read_text())
    return texts, y, splits


def main():
    splits = create_splits(save=True)
    n_total = splits["counts"]["total"]
    print(f"Saved 3-way split -> {SPLIT_PATH}")
    for name in ("train", "val", "test"):
        n = splits["counts"][name]
        tox = splits["toxic_counts"][name]
        print(f"  {name:<5}  n={n:>6} ({n / n_total:5.1%}) | toxic={tox:>5} ({tox / n:5.2%})")


if __name__ == "__main__":
    main()
