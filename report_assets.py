"""Generate the assignment figures and ASR table from recorded evaluation outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
METHODS = (
    ("random", "Fixed random"),
    ("gradcam", "Fixed Grad-CAM"),
    ("learned_gradcam", "Learned, Grad-CAM init"),
    ("learned_random", "Learned, random init"),
)
CONDITIONS = (("untargeted", 256), ("untargeted", 512), ("targeted", 256), ("targeted", 512))


def write_table(results, destination):
    """Write ASR with each numerator and denominator in the report's table order."""
    grouped = {(row["method"], row["mode"], row["budget"]): row for row in results}
    with destination.open("w", newline="", encoding="utf-8") as output:
        table = csv.writer(output)
        table.writerow(["Method", "Untargeted 25%", "Untargeted 50%", "Targeted 25%", "Targeted 50%"])
        for method, name in METHODS:
            if (method, *CONDITIONS[0]) in grouped:
                cells = [grouped[method, mode, k] for mode, k in CONDITIONS]
                table.writerow([name, *(f"{row['asr']:.2%} ({row['successes']}/{row['total']})"
                                        for row in cells)])


def draw_gradcam_grid(examples, destination):
    """Show both Grad-CAM maps and their binary masks on five clean-correct images."""
    from matplotlib import pyplot as plt

    if len(examples["images"]) < 5:
        raise ValueError("Grad-CAM grid requires at least five examples.")
    figure, axes = plt.subplots(5, 7, figsize=(10.2, 8.4))
    headers = ("Original", "Untargeted\nGrad-CAM", "Untargeted\n25% mask", "Untargeted\n50% mask",
               "Targeted\nGrad-CAM", "Targeted\n25% mask", "Targeted\n50% mask")
    for row, panels in enumerate(axes):
        image = examples["images"][row].transpose(1, 2, 0)
        label, target = examples["labels"][row], examples["targets"][row]
        panels[0].imshow(image, interpolation="nearest")
        panels[0].text(0.5, -0.08, f"#{examples['indices'][row]} {CLASSES[label]} → {CLASSES[target]}",
                       ha="center", va="top", fontsize=7.5, transform=panels[0].transAxes)
        for col, mode in ((1, "untargeted"), (4, "targeted")):
            heatmap = examples[f"cam_{mode}"][row]
            spread = float(np.ptp(heatmap))
            normalized = (heatmap - heatmap.min()) / spread if spread else np.zeros_like(heatmap)
            panels[col].imshow(image, interpolation="nearest")
            panels[col].imshow(normalized, cmap="inferno", alpha=0.65 * normalized,
                               interpolation="nearest", vmin=0, vmax=1)
            if spread == 0:
                panels[col].text(0.5, -0.08, "Constant CAM", ha="center", va="top", fontsize=7.5,
                                 transform=panels[col].transAxes)
            for offset, budget in enumerate((256, 512), start=1):
                panels[col + offset].imshow(examples[f"mask_gradcam_{mode}_{budget}"][row, 0],
                                            cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, title in zip(axes[0], headers):
        axis.set_title(title, fontsize=10)
    figure.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.045, wspace=0.09, hspace=0.32)
    figure.savefig(destination, dpi=220)
    plt.close(figure)


def draw_learned_grid(examples, destination, mode, budget):
    """Compare fixed Grad-CAM and both final learned masks for three images."""
    from matplotlib import pyplot as plt

    if len(examples["images"]) < 3:
        raise ValueError("Learned-mask grid requires at least three examples.")
    figure, axes = plt.subplots(3, 4, figsize=(7.8, 6.4))
    headers = ("Original", "Fixed Grad-CAM", "Learned\nGrad-CAM init", "Learned\nRandom init")
    for row, panels in enumerate(axes):
        panels[0].imshow(examples["images"][row].transpose(1, 2, 0), interpolation="nearest")
        label, target = examples["labels"][row], examples["targets"][row]
        captions = [f"#{examples['indices'][row]} {CLASSES[label]} → {CLASSES[target]}"]
        for axis, method in zip(panels[1:], ("gradcam", "learned_gradcam", "learned_random")):
            key = f"{method}_{mode}_{budget}"
            axis.imshow(examples[f"mask_{key}"][row, 0], cmap="gray", vmin=0, vmax=1,
                        interpolation="nearest")
            captions.append(f"Prediction: {CLASSES[examples[f'prediction_{key}'][row]]}")
        for axis, caption in zip(panels, captions):
            axis.set_axis_off()
            axis.text(0.5, -0.09, caption, ha="center", va="top", fontsize=8, transform=axis.transAxes)
    for axis, title in zip(axes[0], headers):
        axis.set_title(title, fontsize=10)
    figure.suptitle(f"{mode.capitalize()} at {budget / 1024:.0%} ({budget} pixels)", fontsize=12)
    figure.subplots_adjust(left=0.04, right=0.96, top=0.83, bottom=0.06, wspace=0.18, hspace=0.35)
    figure.savefig(destination, dpi=220)
    plt.close(figure)


def main():
    """Generate the selected table or figure in the requested directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("table", "gradcam", "learned"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("untargeted", "targeted"), default="targeted")
    parser.add_argument("--budget", type=int, choices=(256, 512), default=512)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.asset == "table":
        metadata = json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
        write_table(metadata["results"], args.output)
    else:
        with np.load(args.run / "examples.npz", allow_pickle=False) as examples:
            if args.asset == "gradcam":
                draw_gradcam_grid(examples, args.output)
            else:
                draw_learned_grid(examples, args.output, args.mode, args.budget)


if __name__ == "__main__":
    main()
