"""Build the final graded-assignment PDF from a complete CIFAR-10 test run."""

import argparse
import csv
import json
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
    story = []

    def add(value, style="BodyText"):
        """Append styled, lightly marked up text to the report body."""
        story.append(Paragraph(value, styles[style]))

    add("Sparse Adversarial Attacks<br/>with Grad-CAM and Learnable Masks", "Title")
    add("Graded Assignment 1   |   CIFAR-10 / clean ResNet-18", "Caption")
    add("Evaluation protocol", "Heading2")
    add(f"Our clean ResNet-18 uses a {config['stem']} stem and reaches <b>{metrics['clean_accuracy']:.2%}</b> "
        f"clean top-1 accuracy ({denominator:,} / {metrics['clean_total']:,}). Every column in Table 1 uses the "
        f"same {denominator:,} clean-correct test images. The model runs in evaluation mode with fixed weights. "
        f"RGB normalization uses mean ({mean}) and standard deviation ({std}).")
    if {"epoch", "val_size", "val_accuracy"} <= config.keys():
        add(f"We trained the model from random weights and used {config['val_size']:,} held-out training images "
            f"to pick a checkpoint. We used epoch {config['epoch']}, which scored {config['val_accuracy']:.2%} "
            "on that validation split.")
    add("A shared RGB mask selects 256 or 512 spatial positions at 25% and 50%, respectively. The pixel-space "
        "perturbation is bounded by 2/255 per channel. The image is formed in [0, 1] and then normalized. "
        "The implementation verifies the final mask, changed-pixel count, amplitude and image range before scoring.")
    add("An untargeted attempt succeeds when the top-1 class differs from the true label y. A targeted attempt "
        "succeeds when it equals t = (y + 1) mod 10. We maximize cross-entropy for y in the untargeted case and "
        "minimize cross-entropy for t in the targeted case. Both fixed masks use identical PGD settings.")
    add(f"All methods use {metrics['steps']} updates with step size {metrics['alpha']:.6f} and seed "
        f"{metrics['seed']}. Methods share the initial random perturbation before masking. The initial "
        "perturbation and every update are projected onto the intersection of the amplitude and pixel bounds.")
    add("Table 1. Attack success rate and successes per clean-correct test cohort.", "Caption")
    story.append(result_table(assets / "asr.csv", styles))
    if repository:
        story.append(Spacer(1, 8))
        url = escape(repository, {'"': '&quot;'})
        add(f'Code and commands are available in the <link href="{url}" color="#205a68">GitHub repository</link>.')

    story.append(PageBreak())
    add("Part A. Fixed Grad-CAM and random masks", "Heading1")
    layer_reason = (" With the standard stem, layer4 is 1 x 1 on CIFAR-10, so we take Grad-CAM from "
                    "a layer that retains spatial variation.") if config["stem"] == "standard" else ""
    add(f"We compute Grad-CAM on <b>{metrics['cam_layer']}</b>, which has an observed {cam_size} output. Higher "
        "Grad-CAM values mark spatial evidence for the chosen logit. We use y to identify evidence supporting "
        "the current correct decision in the untargeted mode and t to identify evidence for the requested class "
        "in the targeted mode. In each case we spatially average the logit gradients, weight the feature maps, "
        f"apply ReLU, resize bilinearly to 32 x 32 and take the top k pixels.{layer_reason}")
    add(f"A seeded random permutation selects the random baseline and resolves tied CAM scores. The CAM was "
        f"constant for {constants['untargeted']:,} untargeted maps and {constants['targeted']:,} targeted maps. "
        "On those inputs, the tied ranking gives the same mask as the matched random baseline.")
    picture_width = 468
    story.append(Image(str(assets / "gradcam.png"), width=picture_width, height=picture_width * 8.4 / 10.2))
    add("Figure 1. First five clean-correct test images in dataset order. Heatmaps are scaled per image for display. "
        "White mask pixels are eligible to change.", "Caption")
    cam_vs_random = differences("gradcam", "random")
    cam_answer = "Grad-CAM beat the random mask in all four settings. " if min(cam_vs_random) > 0 else ""
    u25, u50, t25, t50 = cam_vs_random
    add(f"<b>Does Grad-CAM help?</b> {cam_answer}At 25% and 50%, its untargeted ASR changed by {u25:+.2f} and "
        f"{u50:+.2f} percentage points relative to random. For the targeted attack the differences were {t25:+.2f} "
        f"and {t50:+.2f} points. We used the target logit because the targeted attack has to make one specific class win.")
    cam_untargeted, cam_targeted = gain("gradcam")
    random_untargeted, random_targeted = gain("random")
    add(f"<b>What changes at 50%?</b> Moving from 25% to 50% changed untargeted ASR by {cam_untargeted:+.2f} "
        f"points with Grad-CAM and {random_untargeted:+.2f} with random masks. Targeted ASR changed by "
        f"{cam_targeted:+.2f} and {random_targeted:+.2f} points, respectively.")

    story.append(PageBreak())
    add("Part B. Jointly learned masks", "Heading1")
    add(f"Each image gets its own 32 x 32 score grid and RGB perturbation. We apply sigmoid to the scores while "
        f"optimizing, updating them with Adam (learning rate {metrics['mask_lr']:g}) and the perturbation with "
        f"projected gradient sign steps. The objective penalizes the square of each mask's mean-weight deviation "
        f"from k/1024 with coefficient {metrics['mass_penalty']:g}.")
    add("We assign the same evenly spaced initial scores in either Grad-CAM rank order or random rank order. "
        "The scores span logit(k/1024) plus or minus 0.5. Both runs share the initial perturbation, number of "
        "steps and optimizer settings. After optimization, we select the k highest scores and recompute the prediction "
        "using that hard binary mask and the final learned perturbation.")
    picture_width = 410
    story.append(Image(str(assets / "learned.png"), width=picture_width, height=picture_width * 6.4 / 7.8))
    add("Figure 2. Fixed Grad-CAM and both learned masks for the first three clean-correct test images, shown for "
        "the targeted setting at 50%. The labels below the masks give the resulting top-1 prediction.", "Caption")
    learned_cam = differences("learned_gradcam", "gradcam")
    learned_random = differences("learned_random", "gradcam")
    learning_answer = "Both learned masks beat fixed Grad-CAM in every setting. " if min(learned_cam + learned_random) > 0 else ""
    add(f"<b>Does learning help?</b> {learning_answer}At 50% untargeted, the ASR was "
        f"{asr['gradcam', 'untargeted', 512]:.2%} with the fixed mask, "
        f"{asr['learned_random', 'untargeted', 512]:.2%} with random-start learning, and "
        f"{asr['learned_gradcam', 'untargeted', 512]:.2%} with Grad-CAM-start learning. The masks in Figure 2 "
        "show that learning can select pixels outside the main Grad-CAM regions.")
    init_changes = differences("learned_gradcam", "learned_random")
    init_answer = "Starting from Grad-CAM helped in all four settings. " if min(init_changes) > 0 else ""
    add(f"<b>Does initialization help?</b> {init_answer}Relative to a random start, the change in ASR ranged from "
        f"{min(init_changes):+.2f} to {max(init_changes):+.2f} percentage points. This comparison uses one checkpoint "
        "and one seed.")
    if all(0 < start_gain < learning_gain for start_gain, learning_gain in zip(init_changes, learned_random)):
        add("In each setting, learning the mask gave a bigger improvement than changing the initialization.")
    add("References", "Heading2")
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
