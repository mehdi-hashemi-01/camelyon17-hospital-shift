<div align="center">

# Camelyon17 Hospital Shift

**How reliable is a tumor-patch classifier when the hospital changes?**

*Histopathology · Domain generalization · Confidence calibration · Slide-level error analysis*

[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)](#baseline)
[![Dataset](https://img.shields.io/badge/WILDS-Camelyon17-087E8B)](#dataset)
[![Workflow](https://img.shields.io/badge/Research-Stages_01--10-475569)](#research-stages)

[Overview](#overview) · [Key results](#key-results) · [Visual error analysis](#visual-error-analysis) · [Research stages](#research-stages) · [Reproduce](#reproduction)

<img src="assets/06_analyze_calibration/validation_calibration.png" width="92%" alt="Reliability curves and patch counts for source hospitals and the held-out validation hospital" />

*At hospital 1, mean confidence reached 92.53% while accuracy reached 87.64%.*

</div>

## Overview

Camelyon17 Hospital Shift follows the same ResNet-18 predictions from a hospital-level score down to individual tissue patches. The calibration curve above shows how confidence transfers. The paired images and slide maps below show where the classifier missed positives.

## Key results

| Split | Hospital IDs | Patches | Accuracy | Mean confidence | Binary Brier ↓ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|
| `id_val` | 0, 3, 4 | 33,560 | 93.75% | 93.74% | 0.0469 | 0.36 pp |
| `val` | 1 | 34,904 | 87.64% | 92.53% | 0.0952 | 4.89 pp |

Accuracy fell by **6.11 percentage points** at hospital 1. Mean confidence fell by just **1.20 points** using the unrounded results. Binary Brier measures squared error in the predicted probability of class 1. ECE is the patch-count-weighted absolute gap between accuracy and mean predicted-class confidence across seven bins with edges at 50, 60, 70, 80, 90, 95, 99 and 100%.

### High-confidence predictions

The stage 05 export contains 68,464 unique patch IDs. Stage 07 separates false negatives (FN) from false positives (FP) at two confidence levels. Each error rate uses all patches in its row as the denominator.

| Split | Confidence | Patches | FN | FP | Error rate |
|---|---|---:|---:|---:|---:|
| id_val | 95% to <99% | 7,898 | 149 | 47 | 2.48% |
| val | 95% to <99% | 7,344 | 343 | 239 | 7.92% |
| id_val | 99% to 100% | 16,026 | 66 | 8 | 0.46% |
| val | 99% to 100% | 15,945 | 453 | 127 | 3.64% |

## Visual error analysis

### Where the model missed positives

At hospital 1, **376 of 453** false negatives with confidence ≥99% came from slide 16. On that slide the model missed 376 of 2,502 actual positives in the confidence band (15.03%). On slide 13 it missed 5 of 5,738 (0.09%).

The review sampled 12 FN/TP pairs and 12 FP/TN pairs across slides. All 24 pairs in this run had a same-slide control. The panels show examples across slides, so their composition should not be used to estimate error prevalence.

<p align="center"><a href="assets/08_review_high_confidence_errors/fn_vs_tp.png"><img src="assets/08_review_high_confidence_errors/fn_vs_tp.png" width="85%" alt="Missed positives paired with correctly classified positives" /></a></p>

<details><summary>View false positives and their same-slide negative controls</summary>

<p align="center"><a href="assets/08_review_high_confidence_errors/fp_vs_tn.png"><img src="assets/08_review_high_confidence_errors/fp_vs_tn.png" width="85%" alt="False positives paired with correctly classified negatives" /></a></p>

</details>

### How bright area relates to misses

Stage 09 measured the fraction of each original RGB patch with **all three channels ≥220/255**. Across all confidence levels, missed positives on slide 16 had a median bright area of **48.21%**, compared with **3.67%** for correctly classified positives. On slide 13 the corresponding medians were **0.07%** and **0.14%**.

<p align="center"><a href="assets/09_analyze_slide_error_patterns/positive_patch_maps.png"><img src="assets/09_analyze_slide_error_patterns/positive_patch_maps.png" width="85%" alt="Patch coordinates showing true positives and false negatives on slides 16 and 13" /></a></p>

<p align="center"><a href="assets/09_analyze_slide_error_patterns/bright_area_distributions.png"><img src="assets/09_analyze_slide_error_patterns/bright_area_distributions.png" width="85%" alt="Cumulative distributions of bright area in correctly detected and missed positives" /></a></p>

Stage 10 checked the other eight slides from hospital 1 using the same brightness definition. The table gives **missed positives / actual positives** for all confidence levels. An empty bin has no rate.

| Slide | 0–<10% bright | 10–<30% | 30–<50% | 50–100% |
|---|---:|---:|---:|---:|
| 16 · reference | 57/2,298 | 119/757 | 308/550 | 427/489 |
| 17 | 85/546 | 18/46 | 18/30 | 5/7 |
| 12 | — | 8/24 | 28/79 | 18/54 |
| 11 | 691/3,226 | — | — | — |

Slide 17 also showed increasing error rates with bright area, although its brightest bin contained only seven patches. Slide 12 stayed near 33–35% across its populated bins. Slide 11 alone accounted for **691 of 1,054 misses** across the eight remaining slides, all in the lowest brightness bin. Bright area describes a slide-specific association. Nearby patches share tissue context, and these results come from one development hospital and one model run.

<p align="center"><a href="assets/10_validate_brightness_error_patterns/remaining_slides.png"><img src="assets/10_validate_brightness_error_patterns/remaining_slides.png" width="85%" alt="False-negative rates with counts for the eight remaining slides" /></a></p>

<details><summary>View the same heatmap for reference slides 13 and 16</summary>

<p align="center"><a href="assets/10_validate_brightness_error_patterns/reference_slides.png"><img src="assets/10_validate_brightness_error_patterns/reference_slides.png" width="85%" alt="Error counts and rates on the two reference slides" /></a></p>

</details>

## Dataset

Each input is a 96 × 96 RGB tissue patch. The binary label records whether the central 32 × 32 region contains any tumor tissue. The hospital defines the domain. Multiple patches can come from the same slide.

| Official split | Role in this project |
|---|---|
| train | Fit the classifier using patches from three source hospitals |
| id_val | Measure performance on held-out patches from source hospitals |
| val | Measure performance at a fourth hospital during development |
| test | Reserve the fifth hospital for the final study |

[WILDS benchmark paper](https://proceedings.mlr.press/v139/koh21a.html) · [Dataset archive, labeled v1.0, 10.7 GB](https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/main/camelyon17_v1.0.tar.gz?download=true)

## Baseline

The first training script fits a two-class linear head on ImageNet-pretrained ResNet-18 features. Images keep their original size. The backbone weights and batch normalization statistics remain fixed. The head trains for one pass over the official training split with Adam, learning rate 0.001, batch size 64 and seed 42.

<details>
<summary>Worked example · two hospitals, eight synthetic patches</summary>

Eight synthetic patches illustrate confidence under hospital shift. Each classifier predicts class 1 when its probability reaches 0.5. Confidence is the probability assigned to the chosen class.

| Hospital | Correct (both models) | Accuracy | Model A confidence | Model B confidence |
|---|---:|---:|---:|---:|
| Source | 3/4 | 75% | 75% | 95% |
| Unseen | 2/4 | 50% | 75% | 95% |

[Input predictions](baseline/data/toy_predictions.csv) · [Calculated results](results/toy_summary.csv) · [Hand calculation](reports/01_two_hospitals.md)

</details>

## Research stages

| Stage |Script in `baseline/` | Output |
|---|---|---|
| 01 | [`01_compare_confidence.py`](baseline/01_compare_confidence.py) | Worked example in `results/toy_summary.csv` |
| 02 | [`02_inspect_dataset.py`](baseline/02_inspect_dataset.py) | Split, hospital and class counts |
| 03 | [`03_train_linear_probe.py`](baseline/03_train_linear_probe.py) | `models/resnet18_linear_head.pt` |
| 04 | [`04_evaluate_validation.py`](baseline/04_evaluate_validation.py) | `results/validation_metrics.csv` |
| 05 | [`05_export_validation_predictions.py`](baseline/05_export_validation_predictions.py) | `validation_predictions.csv` with original dataset IDs, labels, probabilities and confidence |
| 06 | [`06_analyze_calibration.py`](baseline/06_analyze_calibration.py) | `calibration_bins.csv` and reliability figure |
| 07 | [`07_analyze_high_confidence_errors.py`](baseline/07_analyze_high_confidence_errors.py) | `high_confidence_errors.csv` and `high_confidence_error_summary.csv` |
| 08 | [`08_review_high_confidence_errors.py`](baseline/08_review_high_confidence_errors.py) | `visual_review_samples.csv`, `visual_review_slide_summary.csv` and two paired-image panels |
| 09 | [`09_analyze_slide_error_patterns.py`](baseline/09_analyze_slide_error_patterns.py) | `slide_positive_patch_details.csv`, `slide_error_pattern_summary.csv`, coordinate maps and brightness distributions |
| 10 | [`10_validate_brightness_error_patterns.py`](baseline/10_validate_brightness_error_patterns.py) | `brightness_error_by_slide.csv` and two slide-level heatmaps |

## Reproduction

Extract the labeled archive to `baseline/data/camelyon17_v1.0/` so that `metadata.csv` and `patches/` sit side by side. Install matching PyTorch and torchvision builds for your device and the dependencies in `baseline/requirements.txt`. The analysis scripts also use pandas, NumPy, Pillow and Matplotlib. The first training run downloads the ImageNet weights if they are absent from the local cache.

Run the scripts above in numerical order using **Run** in PyCharm, or run an individual script from the repository root, for example `python baseline/06_analyze_calibration.py`. Scripts 06–07 read the exported predictions. Scripts 08–10 also read the original metadata and patch images. None of stages 06–10 require model retraining.

Numeric outputs are written to `results/`. Figures are saved as PNGs in `assets/<script_stem>/`. Each rerun replaces that stage’s outputs.

## Evaluation scope and next experiment

These results cover one frozen-backbone training run and one held-out development hospital. Hospital 2 is reserved for final evaluation. The planned stage 11 comparison starts from the same checkpoint and compares continued head-only training with fine-tuning the final ResNet block.
