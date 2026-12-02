<div align="center">

# Camelyon17 Hospital Shift

**How reliable is a tumor-patch classifier when the hospital changes?**

*Histopathology · Domain generalization · Confidence calibration · Slide-level error analysis*

[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)](#baseline)
[![Dataset](https://img.shields.io/badge/WILDS-Camelyon17-087E8B)](#dataset)
[![Workflow](https://img.shields.io/badge/Research-Stages_01--13-475569)](#research-stages)

[Overview](#overview) · [Key results](#key-results) · [Visual error analysis](#visual-error-analysis) · [Fine-tuning and calibration](#fine-tuning-and-calibration) · [Research stages](#research-stages) · [Reproduce](#reproduction)

<img src="assets/06_analyze_calibration/validation_calibration.png" width="92%" alt="Reliability curves and patch counts for source hospitals and the held-out validation hospital" />

*For the frozen-backbone baseline at hospital 1, mean confidence reached 92.53% while accuracy reached 87.64%.*

</div>

## Overview

Camelyon17 Hospital Shift follows the same ResNet-18 predictions from a hospital-level score down to individual tissue patches. The calibration curve above shows how confidence transfers. The paired images and slide maps below show where the classifier missed positives.

## Key results

### Frozen-backbone baseline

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

## Fine-tuning and calibration

### Stage 11 · Does opening the last residual block help?

Both models started from the stage 03 checkpoint and trained for one additional epoch on identical mini-batches. Adam updated the classifier at a learning rate of 0.001 in both arms. The second arm also updated `layer4` at 0.00001. Batch normalization running statistics stayed fixed. The table shows hospital 1 validation results for seed 42.

| Model | Accuracy | Sensitivity | False-positive rate | Brier ↓ | ECE ↓ |
|:--|--:|--:|--:|--:|--:|
| `baseline` | 87.64% | 86.50% | 11.21% | 0.0952 | 4.89 pp |
| `fc_only` | 88.01% | 85.58% | 9.56% | 0.0933 | 4.88 pp |
| `layer4_fc` | 90.52% | 91.46% | 10.41% | 0.0747 | 4.64 pp |

Opening the last block detected **1,026 additional positive patches** at the cost of **148 additional false positives** relative to head-only continuation. This yielded 878 more correct predictions on the same 34,904 patches.

<p align="center"><a href="assets/11_compare_linear_probe_vs_layer4/20261130_092356_669873/validation_comparison.png"><img src="assets/11_compare_linear_probe_vs_layer4/20261130_092356_669873/validation_comparison.png" width="88%" alt="Seed 42 accuracy, sensitivity and false-positive rates for the three models" /></a></p>

### Stage 12 · Does the gain survive a change in batch order?

Seeds 11 and 23 repeated the paired continuation experiment from the same starting weights. Each row gives the hospital 1 difference between `layer4_fc` and `fc_only`, in percentage points.

| Continuation seed | Δ accuracy | Δ sensitivity | Δ false-positive rate | Δ ECE |
|--:|--:|--:|--:|--:|
| 42 | +2.52 | +5.88 | +0.85 | -0.24 |
| 11 | +2.46 | +2.63 | -2.29 | +0.14 |
| 23 | +2.58 | +6.92 | +1.75 | -0.63 |

The accuracy gain averaged **2.52 ± 0.06 pp** (mean ± sample SD across three continuation seeds). Sensitivity rose in every run. False-positive rates rose in two runs and fell in one. On source validation, accuracy improved by 3.30 pp on average.

The counts below follow the same positive patch IDs in every run. A net correction is one head-only error recovered by fine-tuning, minus one previously correct patch lost. Bright subgroups have at least 30% bright area.

| Fixed subgroup | Patches | Seed 42 | Seed 11 | Seed 23 |
|:--|--:|--:|--:|--:|
| Slide 11 · all positives | 3,226 | +339 | +193 | +403 |
| Slide 16 · bright positives | 1,039 | +148 | +18 | +199 |
| Slide 17 · bright positives | 37 | +1 | +3 | +7 |

<p align="center"><a href="assets/12_check_layer4_reproducibility/ddca683511606d13/paired_seed_comparison.png"><img src="assets/12_check_layer4_reproducibility/ddca683511606d13/paired_seed_comparison.png" width="88%" alt="Paired effects across three seeds and net corrections in fixed slide subgroups" /></a></p>

### Stage 13 · Does source-fitted temperature scaling transfer?

For each fine-tuned model, a single positive temperature was fitted by minimizing negative log-likelihood (NLL) on `id_val`, using log-odds reconstructed from the saved class-1 probabilities. That temperature was then applied to hospital 1. Each pair of values below shows **before → after** on `val`.

| Seed | Temperature | NLL ↓ | Brier ↓ | ECE ↓ (pp) | Errors at confidence ≥99% |
|--:|--:|:--|:--|:--|:--|
| 42 | 1.073 | 0.2998 → 0.2876 | 0.0747 → 0.0741 | 4.64 → 4.27 | 545 → 465 |
| 11 | 1.088 | 0.3271 → 0.3108 | 0.0794 → 0.0785 | 5.11 → 4.66 | 641 → 540 |
| 23 | 0.994 | 0.2851 → 0.2861 | 0.0741 → 0.0742 | 4.26 → 4.28 | 461 → 473 |

All three calibration metrics improved for seeds 42 and 11 and worsened slightly for seed 23. **Zero predicted labels changed.** The drop from 545 to 465 for seed 42 means 80 existing errors moved below 99% confidence. After scaling, the 95–99% bin still averaged about 97.5% confidence against 88.7–88.9% accuracy in all three runs.

<p align="center"><a href="assets/13_temperature_reliability.png"><img src="assets/13_temperature_reliability.png" width="88%" alt="Source and hospital 1 reliability curves before and after scaling for all three seeds" /></a></p>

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
| 11 | [`11_compare_linear_probe_vs_layer4.py`](baseline/11_compare_linear_probe_vs_layer4.py) | Paired predictions, validation metrics, subgroup transitions and weight updates |
| 12 | [`12_check_layer4_reproducibility.py`](baseline/12_check_layer4_reproducibility.py) | Per-seed deltas, paired summary statistics and subgroup changes |
| 13 | [`13_calibrate_layer4_temperature.py`](baseline/13_calibrate_layer4_temperature.py) | Temperature metrics, seven-bin reliability tables and before/after curves |

## Reproduction

Extract the labeled archive to `baseline/data/camelyon17_v1.0/` so that `metadata.csv` and `patches/` sit side by side. Install matching PyTorch and torchvision builds for your device and the dependencies in `baseline/requirements.txt`. The analysis scripts also use pandas, NumPy, Pillow and Matplotlib. The first training run downloads the ImageNet weights if they are absent from the local cache.

Run the scripts above in numerical order using **Run** in PyCharm, or run an individual script from the repository root, for example `python baseline/06_analyze_calibration.py`. Scripts 06–07 read the exported predictions. Scripts 08–10 also read the original metadata and patch images. None of stages 06–10 require model retraining.

Stages 11–12 require the original stage 03 checkpoint, the dataset and `settings.py`. Stage 11 writes each run under `results/11_compare_linear_probe_vs_layer4/<run>/`. Stage 12 reuses the saved seed-42 run and trains the other two seeds. If reproducing from a new stage 11 run, set `REFERENCE_RUN` in stage 12 to its folder name.

Stage 13 runs on CPU using NumPy, pandas, SciPy and Matplotlib. The `files` mapping at the top of the script points to the three recorded prediction CSVs. Update these paths when using your own runs. Its outputs are written directly to [temperature metrics](results/13_temperature_metrics.csv), [reliability bins](results/13_reliability_bins.csv) and [the PNG figure](assets/13_temperature_reliability.png).

## Evaluation scope

Stages 11–13 cover three continuation seeds from one initial checkpoint and one held-out development hospital. The spread across seeds measures sensitivity to continuation training order. Source calibration scores use the same split used to fit the temperature. Hospital 1 measures transfer of that calibration. Hospital 2 remains reserved for final evaluation.
