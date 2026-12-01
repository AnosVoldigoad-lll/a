"""Measure all sparse-mask conditions on a shared clean-correct CIFAR-10 cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from masks import (binary_mask, fixed_mask_pgd, gradcam, learned_mask_pgd, pixel_bounds,
                   spatial_order, validate_perturbation)
from model import load_model
from train import validation_split

EPSILON = 2 / 255
BUDGETS = (256, 512)
MODES = ("untargeted", "targeted")
FIXED_METHODS = ("random", "gradcam")
LEARNED_METHODS = ("learned_gradcam", "learned_random")


@torch.no_grad()
def clean_correct_indices(model, dataset, source_indices, device, args):
    """Return the original indices classified correctly within the supplied split."""
    batches = DataLoader(Subset(dataset, source_indices), batch_size=args.batch_size,
                         num_workers=args.workers, pin_memory=device.type == "cuda")
    cohort = []
    offset = 0
    for pixels, labels in batches:
        predicted = model(pixels.to(device, non_blocking=True)).argmax(dim=1).cpu()
        cohort.extend(source_indices[offset + i] for i in (predicted == labels).nonzero().flatten().tolist())
        offset += len(labels)
    return cohort


def evaluate_batch(model, layer, images, labels, generator, args, methods):
    """Return the CAMs, layer size, predictions and final masks for one batch."""
    target = (labels + 1) % 10
    heatmaps, resolution = gradcam(model, layer, images, (labels, target))
    height, width = images.shape[-2:]
    random_scores = torch.rand((len(images), height * width), generator=generator,
                               device=images.device, dtype=torch.float64)
    random_order = random_scores.argsort(dim=1)
    bounds = pixel_bounds(images, EPSILON)

    # Every method starts with the same perturbation before its mask is applied.
    start = torch.rand(images.shape, generator=generator, device=images.device) * (2 * EPSILON) - EPSILON
    start = start.clamp(*bounds)
    settings = {"steps": args.steps, "alpha": args.alpha, "bounds": bounds}
    predictions, final_masks = {}, {}
    for mode, class_labels, heatmap in zip(MODES, (labels, target), heatmaps):
        cam_order = spatial_order(heatmap, random_order)
        targeted = mode == "targeted"
        for budget in BUDGETS:
            for method in methods:
                order = cam_order if method in {"gradcam", "learned_gradcam"} else random_order
                if method in LEARNED_METHODS:
                    perturbed, mask = learned_mask_pgd(
                        model, images, class_labels, targeted, order, budget, start, **settings,
                        mask_lr=args.mask_lr, mass_penalty=args.mass_penalty,
                    )
                else:
                    mask = binary_mask(order, budget, height, width)
                    perturbed = fixed_mask_pgd(model, images, class_labels, targeted, mask, start, **settings)
                validate_perturbation(images, perturbed, mask, budget, EPSILON)
                key = (method, mode, budget)
                with torch.no_grad():
                    predictions[key] = model(perturbed).argmax(dim=1)
                final_masks[key] = mask
    return heatmaps, resolution, predictions, final_masks


def run_sparse(model, dataset, cohort, device, args, metadata):
    """Score all requested conditions and save per-image predictions and figure data."""
    if not cohort:
        raise ValueError("The chosen evaluation cohort has no clean-correct examples.")
    methods = FIXED_METHODS if args.part == "a" else FIXED_METHODS + LEARNED_METHODS
    loader = DataLoader(Subset(dataset, cohort), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    layer_name = args.layer or ("layer4" if model.stem == "cifar" else "layer2")
    layer = getattr(model.backbone, layer_name)
    hit_counts = {(method, mode, budget): 0 for method in methods for mode in MODES for budget in BUDGETS}
    cam_counts = dict.fromkeys(MODES, 0)
    examples = {}
    start = perf_counter()
    seen = 0
    temporary = args.output / "predictions.csv.part"
    with temporary.open("x", newline="", encoding="utf-8") as output:
        rows = csv.writer(output)
        rows.writerow(["index", "label", "target", "method", "mode", "budget", "prediction", "success"])
        for batch, (images, labels) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            heatmaps, resolution, predictions, masks = evaluate_batch(
                model, layer, images, labels, generator, args, methods,
            )
            targets = (labels + 1) % 10
            indices = cohort[seen:seen + len(images)]
            labels_for_csv = labels.tolist()
            targets_for_csv = targets.tolist()
            selected = max(0, min(5 - seen, len(images)))
            if selected:
                entries = {"images": images, "labels": labels, "targets": targets}
                entries.update({f"cam_{mode}": heatmap for mode, heatmap in zip(MODES, heatmaps)})
            for key, pred in predictions.items():
                method, mode, budget = key
                success = (pred == targets) if mode == "targeted" else (pred != labels)
                hit_counts[key] += int(success.sum().item())
                rows.writerows((idx, y, t, method, mode, budget, p, int(hit))
                               for idx, y, t, p, hit in zip(indices, labels_for_csv, targets_for_csv,
                                                             pred.tolist(), success.tolist()))
                if selected:
                    suffix = "_".join(map(str, key))
                    entries[f"mask_{suffix}"] = masks[key]
                    entries[f"prediction_{suffix}"] = pred
            if selected:
                entries["indices"] = torch.tensor(indices)
                for name, tensor in entries.items():
                    examples.setdefault(name, []).append(tensor[:selected].cpu().numpy())
            for mode, heatmap in zip(MODES, heatmaps):
                flat = heatmap.flatten(1)
                cam_counts[mode] += int((flat.amax(dim=1) == flat.amin(dim=1)).sum().item())
            seen += len(images)
            if batch == 1 or batch % 10 == 0 or batch == len(loader):
                output.flush()
                print(f"Sparse evaluation {seen}/{len(cohort)} images ({perf_counter() - start:.1f}s)",
                      flush=True)

    temporary.replace(args.output / "predictions.csv")
    np.savez_compressed(args.output / "examples.npz",
                        **{name: np.concatenate(entries) for name, entries in examples.items()})
    metadata.update({
        "cam_layer": layer_name, "cam_resolution": resolution, "constant_cam_counts": cam_counts,
        "device": str(device), "torch_version": str(torch.__version__), "denominator": seen,
        "epsilon": EPSILON, "steps": args.steps, "alpha": args.alpha, "seed": args.seed,
        "mask_lr": args.mask_lr, "mass_penalty": args.mass_penalty, "batch_size": args.batch_size,
        "seconds": perf_counter() - start,
        "results": [dict(method=m, mode=a, budget=k, successes=hits, total=seen, asr=hits / seen)
                    for (m, a, k), hits in hit_counts.items()],
    })
    (args.output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(hit_counts)} conditions to {args.output / 'metrics.json'}", flush=True)


def main():
    """Select the evaluation split, measure clean accuracy and run the requested conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/clean_resnet18.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=2.5 * EPSILON / 20)
    parser.add_argument("--mask-lr", type=float, default=0.1)
    parser.add_argument("--mass-penalty", type=float, default=10.0)
    parser.add_argument("--layer", choices=("layer1", "layer2", "layer3", "layer4"))
    parser.add_argument("--mean", type=float, nargs=3)
    parser.add_argument("--std", type=float, nargs=3)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--limit", type=int, help="Maximum clean-correct images for timing runs.")
    parser.add_argument("--part", choices=("a", "both"), default="both")
    parser.add_argument("--clean-only", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.alpha, args.batch_size, args.mask_lr) <= 0 or args.mass_penalty < 0:
        parser.error("Use positive steps, alpha, batch size and mask learning rate with a nonnegative penalty.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.output.exists():
        parser.error("The output directory already exists. Choose a new --output path.")

    device = torch.device(args.device)
    model, model_metadata = load_model(args.checkpoint, device, args.mean, args.std)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    validation = args.split == "validation"
    dataset = datasets.CIFAR10(args.data, train=validation, download=True, transform=transforms.ToTensor())
    source_indices = list(range(len(dataset)))
    if validation:
        if "val_size" not in model_metadata or "seed" not in model_metadata:
            parser.error("Validation evaluation requires the checkpoint's validation split metadata.")
        _, source_indices = validation_split(len(dataset), model_metadata["val_size"], model_metadata["seed"])
        source_indices.sort()
    cohort = clean_correct_indices(model, dataset, source_indices, device, args)
    clean_count = len(cohort)
    accuracy = clean_count / len(source_indices)
    metadata = dict(split=args.split, clean_accuracy=accuracy, clean_correct=clean_count,
                    clean_total=len(source_indices), checkpoint_sha256=checkpoint_sha256,
                    model=model_metadata, limited=args.limit is not None)
    args.output.mkdir(parents=True)
    (args.output / "clean.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (args.output / "clean_correct_indices.txt").write_text(
        "".join(f"{idx}\n" for idx in cohort), encoding="utf-8",
    )
    print(f"Clean {args.split} accuracy {accuracy:.2%} ({clean_count}/{len(source_indices)})", flush=True)
    if not args.clean_only:
        run_sparse(model, dataset, cohort[:args.limit], device, args, metadata)


if __name__ == "__main__":
    main()
