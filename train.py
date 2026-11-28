"""Train a clean CIFAR-10 ResNet-18 and save the best validation checkpoint."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import CleanResNet18


def validation_split(count, val_size, seed):
    """Return deterministic training and validation indices from the training set."""
    if not 0 < val_size < count:
        raise ValueError("Validation size must be between zero and the training set size.")
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[val_size:], indices[:val_size]


def training_statistics(images):
    """Compute per-channel population statistics for uint8 training images in pixel space."""
    values = np.arange(256, dtype=np.float64) / 255
    mean, std = [], []
    for channel in range(3):
        counts = np.bincount(images[..., channel].ravel(), minlength=256)
        mu = float(counts @ values / counts.sum())
        variance = counts @ (values - mu) ** 2 / counts.sum()
        mean.append(mu)
        std.append(float(np.sqrt(variance)))
    return mean, std


@torch.no_grad()
def validation_accuracy(model, loader, device):
    """Return top-1 accuracy on the held-out, unaugmented training images."""
    model.eval()
    hits = torch.zeros((), dtype=torch.int64, device=device)
    for images, labels in loader:
        predicted = model(images.to(device, non_blocking=True)).argmax(dim=1)
        hits += (predicted == labels.to(device, non_blocking=True)).sum()
    return hits.item() / len(loader.dataset)


def main():
    """Run clean training and log every epoch with its validation accuracy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/clean_resnet18.pt"))
    parser.add_argument("--stem", choices=("cifar", "standard"), default="standard")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.lr <= 0:
        parser.error("Use positive epochs and learning rate, and a batch size of at least two.")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path = args.checkpoint.with_suffix(".csv")
    if args.checkpoint.exists() or history_path.exists():
        parser.error("Output already exists. Choose a fresh path with --checkpoint.")

    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    clean = datasets.CIFAR10(args.data, train=True, download=True, transform=transforms.ToTensor())
    train_indices, val_indices = validation_split(len(clean), args.val_size, args.seed)
    mean, std = training_statistics(clean.data[train_indices])
    augmented = datasets.CIFAR10(args.data, train=True, transform=transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]))
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_cuda,
                          persistent_workers=args.workers > 0)
    training = DataLoader(Subset(augmented, train_indices), shuffle=True, **loader_options)
    validation = DataLoader(Subset(clean, val_indices), **loader_options)
    model = CleanResNet18(args.stem, mean, std).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=len(training))
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, (args.epochs - 1) * len(training)))
    schedule = SequentialLR(optimizer, [warmup, cosine], milestones=[len(training)])
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    best_accuracy = -1.0
    print(f"Training {args.stem} ResNet-18 on {device}: {len(train_indices)} train, "
          f"{len(val_indices)} validation", flush=True)

    with history_path.open("x", newline="", encoding="utf-8") as history:
        log = csv.writer(history)
        log.writerow(["epoch", "train_loss", "validation_accuracy", "learning_rate", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            model.train()
            loss_total = torch.zeros((), device=device)
            for batch, (images, labels) in enumerate(training, start=1):
                inputs = images.to(device, memory_format=torch.channels_last, non_blocking=True)
                targets = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_cuda):
                    loss = F.cross_entropy(model(inputs), targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                loss_total += loss.detach() * len(images)
                if epoch == 1 and batch % 50 == 0:
                    print(f"Epoch 1, batch {batch}/{len(training)}", flush=True)

            loss = loss_total.item() / len(training.dataset)
            accuracy = validation_accuracy(model, validation, device)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                temporary = args.checkpoint.with_suffix(".tmp")
                torch.save({"model": model.backbone.state_dict(), "mean": mean, "std": std,
                            "epoch": epoch, "val_accuracy": accuracy, "seed": args.seed,
                            "val_size": args.val_size}, temporary)
                temporary.replace(args.checkpoint)
            seconds = perf_counter() - start
            log.writerow([epoch, loss, accuracy, optimizer.param_groups[0]["lr"], seconds])
            history.flush()
            print(f"Epoch {epoch:02d}/{args.epochs}: loss {loss:.4f}, val {accuracy:.2%}, "
                  f"best {best_accuracy:.2%}, {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
