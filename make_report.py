"""Build the final graded-assignment PDF from a complete CIFAR-10 test run."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

CONDITIONS = (("untargeted", 256), ("untargeted", 512), ("targeted", 256), ("targeted", 512))
METHODS = ("random", "gradcam", "learned_gradcam", "learned_random")
INK = colors.HexColor("#17283c")
ACCENT = colors.HexColor("#205a68")


def footer(canvas, doc):
    """Draw the course and page number in the running footer."""
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#cbd5de"))
    canvas.line(doc.leftMargin, 14 * mm, width - doc.rightMargin, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(INK)
    canvas.drawString(doc.leftMargin, 9.5 * mm, "EE 48012 / 58012   |   Graded Assignment 1")
    canvas.drawRightString(width - doc.rightMargin, 9.5 * mm, str(doc.page))


def paragraph_styles():
    """Return the typography shared by every page of the report."""
    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_LEFT
    styles["Title"].fontSize = 25
    styles["Title"].leading = 28
    styles["Title"].textColor = INK
    styles["Heading1"].fontSize = 17
    styles["Heading1"].leading = 20
    styles["Heading1"].textColor = INK
    styles["Heading2"].fontSize = 12
    styles["Heading2"].leading = 15
    styles["Heading2"].textColor = ACCENT
    styles["BodyText"].fontSize = 10
    styles["BodyText"].leading = 14
    styles["BodyText"].spaceAfter = 7
    styles.add(ParagraphStyle("Caption", fontName="Helvetica", fontSize=8.5, leading=11,
                              textColor=INK, spaceBefore=5, spaceAfter=8))
    styles.add(ParagraphStyle("TableHeader", fontName="Helvetica-Bold", fontSize=8.5,
                              leading=11, textColor=colors.white, alignment=TA_CENTER))
    styles.add(ParagraphStyle("TableCell", fontName="Helvetica", fontSize=8.5,
                              leading=11, textColor=INK, alignment=TA_CENTER))
    return styles


def result_table(source, styles):
    """Render the four-method ASR table produced by report_assets.py."""
    with source.open(newline="", encoding="utf-8") as table_file:
        rows = list(csv.reader(table_file))
    cells = [[Paragraph(escape(cell).replace(" (", "<br/>("), styles["TableHeader" if index == 0 else "TableCell"])
              for cell in row] for index, row in enumerate(rows)]
    table = Table(cells, colWidths=[113, 83, 83, 83, 83], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#edf3f5"), colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#cbd5de")),
    ]))
    return table


def load_test_metrics(run):
    """Require a full, sixteen-condition run on the entire clean-correct test cohort."""
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    expected = {(method, mode, budget) for method in METHODS for mode, budget in CONDITIONS}
    observed = {(item["method"], item["mode"], item["budget"]) for item in metrics["results"]}
    cohort = metrics["clean_correct"]
    if (metrics["split"] != "test" or metrics["limited"] or metrics["clean_total"] != 10000
            or metrics["denominator"] != cohort or observed != expected
            or len(metrics["results"]) != len(expected)
            or any(row["total"] != cohort for row in metrics["results"])):
        raise ValueError("The final report requires a completed full CIFAR-10 test run with all methods.")
    return metrics


def build_report(metrics, assets, destination, repository=None):
    """Write the protocol, ASR table, visual comparisons, and measured conclusions."""
    styles = paragraph_styles()
    asr = {(row["method"], row["mode"], row["budget"]): row["asr"] for row in metrics["results"]}

    def differences(left, right):
        """Return the percentage-point differences in the table's column order."""
        return tuple(100 * (asr[left, mode, k] - asr[right, mode, k]) for mode, k in CONDITIONS)

    def gain(method):
        """Summarize the change from the smaller to the larger budget in both modes."""
        return tuple(100 * (asr[method, mode, 512] - asr[method, mode, 256])
                     for mode in ("untargeted", "targeted"))

    cam_size = " x ".join(map(str, metrics["cam_resolution"]))
    denominator = metrics["denominator"]
    constants = metrics["constant_cam_counts"]
    config = metrics["model"]
    mean = ", ".join(f"{x:.5f}" for x in config["mean"])
    std = ", ".join(f"{x:.5f}" for x in config["std"])
    step_size = f"{metrics['alpha']:.6f}"
    if isclose(metrics["alpha"], 2.5 * metrics["epsilon"] / metrics["steps"]):
        step_size += " using the self-study rule 2.5 &times; epsilon / number of steps (Section 5.1)"
    story = []

    def add(value, style="BodyText"):
        """Append styled, lightly marked up text to the report body."""
        story.append(Paragraph(value, styles[style]))

    add("Sparse Adversarial Attacks<br/>with Grad-CAM and Learnable Masks", "Title")
    add("Graded Assignment 1   |   CIFAR-10 / clean ResNet-18", "Caption")
    add("Test setup", "Heading2")
    add(f"The ResNet-18 with the {config['stem']} stem got <b>{metrics['clean_accuracy']:.2%}</b> "
        f"on the clean test set ({denominator:,} out of {metrics['clean_total']:,} images). Table 1 uses only "
        f"those {denominator:,} correctly classified images to calculate attack success rate (ASR). The model's "
        f"weights stay fixed for all attacks. The RGB mean is ({mean}) and the standard deviation is ({std}).")
    if {"epoch", "val_size", "val_accuracy"} <= config.keys():
        add(f"Training started from random weights. On the {config['val_size']:,} validation images held out "
            f"from the training set, the best checkpoint was epoch {config['epoch']} at "
            f"{config['val_accuracy']:.2%} accuracy.")
    add("The 25% mask selects 256 pixels and the 50% mask selects 512. Each selected position is shared by "
        "all three RGB channels, and each channel can change by at most 2/255. The attack changes pixels "
        "in [0, 1] before the model applies normalization.")
    add("The untargeted attack tries to change the predicted class by increasing the loss for the true label y. "
        "The targeted attack tries to predict t = (y + 1) mod 10 by decreasing the loss for that class. "
        "A prediction counts as a success only when it meets the corresponding rule.")
    add(f"All methods share a random start (seed {metrics['seed']}) and use {metrics['steps']} updates. "
        f"The step size is {step_size}. Each update stays within the 2/255 limit and the "
        "valid pixel range. The code checks the final binary mask and pixel budget before scoring.")
    add("Table 1. ASR for each setting, with the number of successful attacks in parentheses.", "Caption")
    story.append(result_table(assets / "asr.csv", styles))
    if repository:
        story.append(Spacer(1, 8))
        url = escape(repository, {'"': '&quot;'})
        add(f'The <link href="{url}" color="#205a68">GitHub repository</link> has the code and the commands for both figures and Table 1.')

    story.append(PageBreak())
    add("Part A. Fixed Grad-CAM and random masks", "Heading1")
    layer_reason = (" With this stem, layer4 is only 1 x 1, so it cannot tell us where to place the mask."
                    if config["stem"] == "standard" else "")
    add(f"Grad-CAM uses <b>{metrics['cam_layer']}</b>, which gives a {cam_size} feature map.{layer_reason} "
        "The untargeted map uses the true class logit because the attack tries to disrupt the current correct "
        "prediction. The targeted map uses the target logit because that class needs to win. The average "
        "gradient gives a weight for each feature map. After summing the weighted maps and applying ReLU, "
        "the heatmap is resized to 32 x 32 with bilinear interpolation. The k highest scores form the mask.")
    add(f"The same random order builds the baseline mask and breaks tied heatmap scores. There were "
        f"{constants['untargeted']:,} constant untargeted maps and {constants['targeted']:,} constant targeted "
        "maps. A constant heatmap makes every score tie, so the mask matches the random baseline on that image.")
    picture_width = 468
    story.append(Image(str(assets / "gradcam.png"), width=picture_width, height=picture_width * 8.4 / 10.2))
    add("Figure 1. First five clean-correct test images in dataset order. Heatmaps are scaled per image for display. "
        "White mask pixels are eligible to change.", "Caption")
    cam_vs_random = differences("gradcam", "random")
    u25, u50, t25, t50 = cam_vs_random
    cam_answer = "Grad-CAM beat the random mask in all four settings. " if min(cam_vs_random) > 0 else ""
    add(f"{cam_answer}At 25% and 50%, the untargeted gains were {u25:+.2f} and {u50:+.2f} percentage points. "
        f"The corresponding targeted differences were {t25:+.2f} and {t50:+.2f} points.")
    cam_untargeted, cam_targeted = gain("gradcam")
    random_untargeted, random_targeted = gain("random")
    add(f"Going from 25% to 50% changed untargeted ASR by {cam_untargeted:+.2f} points for Grad-CAM and "
        f"{random_untargeted:+.2f} points for random. For targeted attacks the changes were {cam_targeted:+.2f} "
        f"and {random_targeted:+.2f} points, respectively. The higher budget keeps the same 2/255 limit per channel.")

    story.append(PageBreak())
    add("Part B. Jointly learned masks", "Heading1")
    add(f"Each image gets its own 32 x 32 grid of mask scores. During the attack, sigmoid turns those scores "
        f"into pixel weights between 0 and 1. Adam updates the scores at a learning rate of {metrics['mask_lr']:g}, "
        f"and projected gradient sign steps update the RGB perturbation. A squared penalty with weight "
        f"{metrics['mass_penalty']:g} keeps the mean mask weight close to k/1024.")
    add("The two runs use the same starting scores, evenly spaced from logit(k/1024) minus 0.5 to "
        "logit(k/1024) plus 0.5. One puts the highest scores at the highest Grad-CAM pixels. The other assigns "
        "them in random order. Both use the same initial perturbation and optimizer settings. At the end, only "
        "the k highest scores are set to 1 and the prediction is made again with the resulting binary mask.")
    picture_width = 410
    story.append(Image(str(assets / "learned.png"), width=picture_width, height=picture_width * 6.4 / 7.8))
    add("Figure 2. Fixed Grad-CAM and both learned masks for the first three clean-correct test images, shown for "
        "the targeted setting at 50%. The labels below the masks give the resulting top-1 prediction.", "Caption")
    learned_cam = differences("learned_gradcam", "gradcam")
    learned_random = differences("learned_random", "gradcam")
    learning_answer = "Both learned masks beat fixed Grad-CAM in every setting. " if min(learned_cam + learned_random) > 0 else ""
    add(f"{learning_answer}In the 50% untargeted setting, ASR was "
        f"{asr['gradcam', 'untargeted', 512]:.2%} with the fixed mask, "
        f"{asr['learned_random', 'untargeted', 512]:.2%} with random-start learning, and "
        f"{asr['learned_gradcam', 'untargeted', 512]:.2%} with Grad-CAM-start learning. Figure 2 shows where "
        "the learned masks add and remove pixels compared with the fixed mask.")
    init_changes = differences("learned_gradcam", "learned_random")
    init_answer = "Starting from Grad-CAM helped in all four settings. " if min(init_changes) > 0 else ""
    add(f"{init_answer}Compared with a random start, the ASR difference ranged from {min(init_changes):+.2f} "
        f"to {max(init_changes):+.2f} percentage points. The comparison uses one checkpoint and one seed.")
    if all(0 < start_gain < learning_gain for start_gain, learning_gain in zip(init_changes, learned_random)):
        add("In each setting, learning the mask gave a bigger improvement than changing the initialization.")
    add("References", "Heading2")
    add("Coskuner et al. Self-Study Assignment 3: Adversarial Training, PGD-10 and Common Corruptions. "
        "EE 48012 / 58012, 2026.", "Caption")
    add("Selvaraju et al. Grad-CAM. ICCV, 2017. Madry et al. Towards Deep Learning Models Resistant to Adversarial "
        "Attacks. ICLR, 2018. Krizhevsky. Learning Multiple Layers of Features from Tiny Images, 2009.", "Caption")

    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(destination), pagesize=A4, topMargin=15 * mm, bottomMargin=20 * mm,
                            rightMargin=16 * mm, leftMargin=16 * mm,
                            title="Graded Assignment 1 - Sparse Adversarial Attacks")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    """Read a full test run and assemble the final report PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", help="Optional GitHub URL for the report.")
    args = parser.parse_args()
    build_report(load_test_metrics(args.run), args.assets, args.output, args.repository)


if __name__ == "__main__":
    main()
