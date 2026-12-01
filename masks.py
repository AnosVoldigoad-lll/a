"""Compute Grad-CAM maps and evaluate sparse perturbations of clean CIFAR-10 models."""

import math

import torch
from torch.nn import functional as F


def gradcam(model, layer, images, classes):
    """Return one BHW heatmap per target tensor and the observed layer resolution.

    Args:
        model: Frozen classifier in evaluation mode, including pixel normalization.
        layer: ResNet layer whose activation is used for Grad-CAM.
        images: BCHW pixels in [0, 1].
        classes: Sequence of B-element tensors with logit indices.

    Returns:
        List of heatmaps resized to the input image, and a pair of layer dimensions.
    """
    activations = []
    hook = layer.register_forward_hook(lambda _module, _inputs, output: activations.append(output))
    try:
        logits = model(images.detach().requires_grad_(True))
    finally:
        hook.remove()
    features, = activations
    resolution = tuple(features.shape[-2:])
    if resolution[0] * resolution[1] <= 1:
        raise ValueError(f"Grad-CAM layer output is {resolution}. Select a spatial layer larger than 1x1.")
    maps = []
    for position, labels in enumerate(classes):
        score = logits.gather(1, labels[:, None]).sum()
        gradient, = torch.autograd.grad(score, features, retain_graph=position + 1 < len(classes))
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        coarse = (weights * features.detach()).sum(dim=1, keepdim=True).relu()
        resized = F.interpolate(coarse, images.shape[-2:], mode="bilinear", align_corners=False)
        maps.append(resized.squeeze(1))
    return maps, resolution


def spatial_order(heatmap, tie_order):
    """Sort pixels by CAM score, keeping the random order when scores tie."""
    shuffled_scores = heatmap.flatten(1).gather(1, tie_order)
    ranked_positions = shuffled_scores.argsort(dim=1, descending=True, stable=True)
    return tie_order.gather(1, ranked_positions)


def binary_mask(order, budget, height, width):
    """Create a B1HW boolean mask from the first budget entries of each ranking."""
    mask = torch.zeros_like(order, dtype=torch.bool)
    return mask.scatter_(1, order[:, :budget], True).reshape(-1, 1, height, width)


def initial_logits(order, budget, height, width):
    """Assign the same set of starting scores to whichever pixel ranking is given."""
    ratio = budget / (height * width)
    center = math.log(ratio / (1 - ratio))
    scores = torch.linspace(center + 0.5, center - 0.5, height * width, device=order.device)
    values = torch.empty_like(order, dtype=scores.dtype)
    return values.scatter_(1, order, scores.expand_as(order)).reshape(-1, 1, height, width)


def pixel_bounds(images, epsilon):
    """Find the allowed delta at each pixel under both the epsilon and image bounds."""
    return (-images).clamp_min(-epsilon), (1 - images).clamp_max(epsilon)


def objective(logits, labels, targeted):
    """Return an objective to maximize for either targeted or untargeted evaluation."""
    loss = F.cross_entropy(logits, labels, reduction="sum")
    return -loss if targeted else loss


def fixed_mask_pgd(model, images, labels, targeted, mask, start, *, steps, alpha, bounds):
    """Optimize a BCHW perturbation while holding the shared-channel mask fixed."""
    delta = start
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        value = objective(model(images + mask * delta), labels, targeted)
        gradient, = torch.autograd.grad(value, delta)
        delta = (delta.detach() + alpha * gradient.sign()).clamp(*bounds)
    return images + mask * delta


def learned_mask_pgd(model, images, labels, targeted, order, budget, start, *, steps, alpha, bounds,
                     mask_lr, mass_penalty):
    """Optimize per-image mask logits with Adam and the perturbation with projected ascent.

    The sigmoid mask is used during optimization, with a penalty on deviation from
    the desired mean mask weight. The returned mask is hard top-k and shared by RGB.
    """
    height, width = images.shape[-2:]
    ratio = budget / (height * width)
    scores = initial_logits(order, budget, height, width).requires_grad_()
    optimizer = torch.optim.Adam([scores], lr=mask_lr, maximize=True)
    delta = start
    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        weights = scores.sigmoid()
        value = objective(model(images + weights * delta), labels, targeted)
        mean_weight = weights.mean(dim=(1, 2, 3))
        penalty = (mean_weight - ratio).square().sum()
        delta_gradient, scores_gradient = torch.autograd.grad(value - mass_penalty * penalty, (delta, scores))
        scores.grad = scores_gradient
        optimizer.step()
        delta = (delta.detach() + alpha * delta_gradient.sign()).clamp(*bounds)
    # Score the attack with the binary mask used at test time.
    ranked = scores.detach().flatten(1).argsort(dim=1, descending=True, stable=True)
    mask = binary_mask(ranked, budget, height, width)
    return images + mask * delta, mask


def validate_perturbation(clean, perturbed, mask, budget, epsilon):
    """Enforce the RGB-shared binary mask, pixel bounds and spatial budget before scoring."""
    if mask.dtype != torch.bool or mask.shape != (len(clean), 1, *clean.shape[-2:]):
        raise ValueError("Expected a boolean B1HW mask shared across RGB channels.")
    difference = (perturbed - clean).abs()
    tolerance = 1e-7
    checks = torch.stack((
        (mask.sum(dim=(1, 2, 3)) <= budget).all(),
        (difference.masked_fill(mask, 0) == 0).all(),
        ((difference > 0).any(dim=1).sum(dim=(1, 2)) <= budget).all(),
        (difference <= epsilon + tolerance).all(),
        ((perturbed >= 0) & (perturbed <= 1)).all(),
    ))
    if not checks.all().item():
        details = dict(zip(("mask_budget", "outside_mask", "pixel_budget", "epsilon", "pixel_range"),
                           checks.tolist()))
        raise ValueError(f"Perturbation failed constraint checks: {details}")
