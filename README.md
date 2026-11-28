# a

## Graded Assignment 1

- [Report PDF](Graded_Assignment_1_Report.pdf)
- [Complete experiment package](https://github.com/AnosVoldigoad-lll/a/releases)

Extract the release archive and run the commands below from its Graded_Assignment_1 folder. The archive includes the trained checkpoint, raw results and figure inputs.

The benchmark compares fixed random, fixed Grad-CAM, and two learned spatial masks on our clean CIFAR-10 ResNet-18. The metric is attack success rate (ASR) over the images that the clean model classified correctly. This run has 8,669 eligible test images and 16 ASRs. The report is in `output/pdf/Graded_Assignment_1_Report.pdf`.

## Environment

Create and activate a Python 3.12 environment. The Windows GPU run used CUDA 12.6 wheels. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

```sh
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install matplotlib==3.11.2 reportlab==5.1.2
```

The first training or evaluation command fetches CIFAR-10 into `data/` with torchvision's integrity checks. To use a downloaded Python archive, place `cifar-10-python.tar.gz` in `data/` before running the command. [CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar.html)

## Train and evaluate

```sh
python train.py --device cuda --stem standard --epochs 50 --batch-size 128 --workers 2 --seed 0 --checkpoint checkpoints/reproduction/clean_resnet18.pt
python evaluate.py --device cuda --checkpoint checkpoints/reproduction/clean_resnet18.pt --clean-only --output results/reproduction/clean
python evaluate.py --device cuda --checkpoint checkpoints/reproduction/clean_resnet18.pt --split validation --limit 500 --output results/reproduction/pilot
python evaluate.py --device cuda --checkpoint checkpoints/reproduction/clean_resnet18.pt --steps 20 --batch-size 64 --seed 0 --output results/reproduction/full
python verify_results.py --run results/reproduction/full --checkpoint checkpoints/reproduction/clean_resnet18.pt
```

Training starts from random weights and uses 45,000 training images. It computes RGB normalization on that subset and selects the best checkpoint on the remaining 5,000 training images. It uses Nesterov SGD with momentum 0.9, weight decay 0.0005, base learning rate 0.1, one epoch of warm-up and cosine decay. The recorded checkpoint reached 87.42% validation accuracy at epoch 49. The default is the standard ResNet-18 stem with Grad-CAM on `layer2` (4×4 for 32×32 images). With `--stem cifar`, the default CAM is on `layer4` (4×4). The runner records the observed size.

The included checkpoint is `checkpoints/clean_resnet18.pt`. Use that path to evaluate the exact trained model with `evaluate.py`. For another compatible checkpoint, pass `--checkpoint PATH` and supply its original RGB statistics with `--mean R G B --std R G B` if the checkpoint lacks normalization metadata.

`--part a` runs the eight fixed-mask conditions. The default full run evaluates all sixteen conditions on the clean-correct subset of the **entire test set**. It saves the exact indices, per-image predictions, aggregate metrics and the first five clean-correct examples for the figures. The joint optimization uses the same projected perturbation update in both initialization conditions. Its evaluation always uses the final hard top-k mask.

The pixel budget is 256 or 512 spatial positions, shared across channels, and the maximum channel-wise change is 2/255. Optimization uses 20 steps by default, a step size of `2.5 × (2/255) / 20`, and matched perturbation starts across conditions. The random permutation also breaks ties in the CAM rankings, including constant heatmaps. The run records the number of constant heatmaps for both classes. The model's normalization runs after the masking and perturbation in raw pixel space.

## Reproduce each figure and table

These commands use the archived test outputs and reproduce the two submitted figures and the table exactly. Use `--run results/reproduction/full` to build assets from a fresh run. On a CUDA rerun of the first 64 clean-correct test images, all 1,024 prediction records matched. One illustrated learned mask selected a different pixel at the same budget, with the same predicted class.

```sh
python verify_results.py

# Table 1. ASR and success counts for all methods and budgets.
python report_assets.py table --run results/full --output results/assets/asr.csv

# Figure 1. Five inputs, both Grad-CAM heatmaps and their masks at both budgets.
python report_assets.py gradcam --run results/full --output results/assets/gradcam.png

# Figure 2. Fixed and learned binary masks on three inputs at the 50% targeted setting.
python report_assets.py learned --run results/full --mode targeted --budget 512 --output results/assets/learned.png

# Assemble the final report once the full run and all three assets exist.
python make_report.py --run results/full --assets results/assets --output output/pdf/Graded_Assignment_1_Report.pdf
```
