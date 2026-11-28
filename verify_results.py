"""Check the complete test run against its checkpoint and per-image predictions."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def verify_results(run, checkpoint):
    """Recompute all 16 ASRs and verify the cohort, checkpoint, and figure samples."""
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    indices = [int(line) for line in (run / "clean_correct_indices.txt").read_text().splitlines()]
    cohort = set(indices)
    if (metrics["split"] != "test" or metrics["limited"] or metrics["clean_total"] != 10_000
            or len(cohort) != len(indices) or len(cohort) != metrics["denominator"]
            or len(cohort) != metrics["clean_correct"] or not cohort <= set(range(10_000))):
        raise ValueError("Expected a full run over a unique clean-correct test cohort.")
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if checkpoint_hash != metrics["checkpoint_sha256"]:
        raise ValueError("The checkpoint hash differs from the evaluated checkpoint.")

    methods = ("random", "gradcam", "learned_gradcam", "learned_random")
    conditions = {(method, mode, k) for method in methods
                  for mode in ("untargeted", "targeted") for k in (256, 512)}
    seen = {key: set() for key in conditions}
    hit_counts = Counter()
    true_labels, example_predictions = {}, {}
    example_indices = indices[:5]
    with (run / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["method"], row["mode"], int(row["budget"])
            index, label, target, prediction, success = (
                int(row[name]) for name in ("index", "label", "target", "prediction", "success")
            )
            if key not in conditions or index not in cohort or index in seen[key]:
                raise ValueError(f"Unexpected or duplicate prediction for {key}, index {index}.")
            if not 0 <= label <= 9 or not 0 <= prediction <= 9 or target != (label + 1) % 10:
                raise ValueError(f"Invalid label, target, or prediction for index {index}.")
            expected_success = target == prediction if key[1] == "targeted" else label != prediction
            if success != expected_success or true_labels.setdefault(index, label) != label:
                raise ValueError(f"Inconsistent label or success flag for {key}, index {index}.")
            seen[key].add(index)
            hit_counts[key] += success
            if index in example_indices:
                example_predictions[key, index] = prediction

    rows = {(row["method"], row["mode"], row["budget"]): row for row in metrics["results"]}
    if set(rows) != conditions or len(metrics["results"]) != len(conditions):
        raise ValueError("The ASR table must have exactly the sixteen assigned conditions.")
    for key, row in rows.items():
        if (seen[key] != cohort or row["total"] != len(cohort) or row["successes"] != hit_counts[key]
                or row["asr"] != hit_counts[key] / len(cohort)):
            raise ValueError(f"Counts, ASR, or cohort mismatch in {key}.")

    with np.load(run / "examples.npz", allow_pickle=False) as examples:
        if examples["indices"].tolist() != example_indices:
            raise ValueError("The figures must use the first five clean-correct test examples.")
        for key in conditions:
            suffix = "_".join(map(str, key))
            mask = examples[f"mask_{suffix}"]
            expected = [example_predictions[key, index] for index in example_indices]
            if (mask.dtype != np.bool_ or mask.shape != (5, 1, 32, 32)
                    or not (mask.sum(axis=(1, 2, 3)) == key[2]).all()
                    or examples[f"prediction_{suffix}"].tolist() != expected):
                raise ValueError(f"Figure mask or prediction mismatch for {key}.")
    print(f"Verified {len(cohort):,} test images, {len(conditions)} ASRs, "
          f"{len(cohort) * len(conditions):,} predictions, and the linked checkpoint.")


def main():
    """Run the result audit on the recorded test outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/full"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/clean_resnet18.pt"))
    args = parser.parse_args()
    verify_results(args.run, args.checkpoint)


if __name__ == "__main__":
    main()
