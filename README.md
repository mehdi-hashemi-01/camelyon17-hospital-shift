<div align="center">

# Camelyon17 Hospital Shift

**Tumor patch classification, slide-level errors, and confidence calibration across hospitals**

![Python](https://img.shields.io/badge/Python-Analysis-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?logo=pytorch&logoColor=white)
[![Dataset](https://img.shields.io/badge/Dataset-Camelyon17-F7C948)](#dataset)
![Validation patches](https://img.shields.io/badge/Validation_patches-68%2C464-25665B)
![Stages](https://img.shields.io/badge/Analysis-20_stages-25665B)

[Overview](#overview) · [Dataset](#dataset) · [Key findings](#key-findings) · [Results](#results) · [Methodology](#methodology) · [Run locally](#run-locally)

</div>

## Overview

A classifier trained on three hospitals reached 93.75% accuracy on source validation. At hospital 1 its accuracy fell to 87.64%, yet its mean confidence stayed above 92%. This study traces that gap to individual slides, tests whether fine-tuning recovers missed positives, and measures how many labeled patches from a new hospital help calibrate confidence.

> Hospital 1 is the development hospital. Its results determined the sampling protocol before evaluation at hospital 2. There, target calibration lowered mean patient NLL, although only two of seven patients benefited.

## Research questions

| Question | Analysis |
|:--|:--|
| How does confidence change at a new hospital? | Compare accuracy, Brier score and reliability across validation splits. |
| Where do confident errors occur? | Pair errors with same-slide controls and map missed positives against bright area. |
| Can fine-tuning recover missed positives? | Compare head-only and last-block training across three continuation seeds. |
| How much can target labels help? | Compare source calibration with 128 or 512 patches from other patients. |

## Dataset

Each observation is a 96 × 96 RGB tissue patch. The positive class indicates tumor tissue in the central 32 × 32 region. Patches are nested within slides and patients. The official hospital split defines which data each experiment can use.

| Split | Hospitals | Patches | Use |
|---|---|---:|---|
| `train` | 0, 3, 4 | 302,436 | Train the classifier |
| `id_val` | 0, 3, 4 | 33,560 | Evaluate source performance and fit the stage 13 temperature |
| `val` | 1 | 34,904 | Study hospital shift and, in stages 14–16, evaluate calibration on patients held out one at a time |
| `test` | 2 | 85,054 | Stage 17 uses 128 labels from two patients for calibration and 47,888 patches from seven other patients for evaluation |

[WILDS benchmark paper](https://proceedings.mlr.press/v139/koh21a.html) · [Camelyon17 v1.0 labeled dataset archive](https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/main/camelyon17_v1.0.tar.gz?download=true)

## Key findings

| Metric | Result |
|:--|--:|
| Baseline accuracy, source → hospital 1 | 93.75% → 87.64% |
| Mean baseline confidence at hospital 1 | 92.53% |
| Hospital 1 false negatives at ≥99% confidence traced to slide 16 | 376 of 453 |
| Average accuracy gain over head-only continuation | +2.52 pp |
| Hospital 1 · single-draw mean patient NLL, source → 128 → 512 target patches | 0.3338 → 0.2892 → 0.2846 |
| Patients with lower NLL at 512 patches than with source calibration | The same 5 of 8 in every seed |
| Hospital 2 · mean patient NLL, source → target | 0.2555 → 0.2501 |
| Hospital 2 · patients with lower NLL after target calibration | The same 2 of 7 in every seed |
| Post-hoc stability at hospital 2 · fits reaching the temperature bound, plain → regularized | 13 of 3,240 → 0 of 3,240 |

![Baseline reliability curves and patch counts on source and target validation](assets/06_analyze_calibration/validation_calibration.png)

## Results

### 1. From a confidence example to a trained baseline

Stage 01 uses eight synthetic patches to illustrate why two classifiers can have the same accuracy and different confidence. Both get three of four source examples and two of four target examples right. One reports 75% confidence on average and the other 95%. [Worked example](reports/01_two_hospitals.md)

Stage 02 checks the real dataset's split, hospital and label counts. Stage 03 trains a two-class linear head on an ImageNet-pretrained ResNet-18 for one epoch with Adam (learning rate 0.001, batch size 64, seed 42). Patches retain their original resolution. The backbone weights and batch normalization statistics stay fixed. Stage 04 evaluates both validation splits. Stage 05 exports one row per patch and checks the results against stage 04.

### 2. Baseline performance across hospitals

| Split | Hospital IDs | Patches | Accuracy | Mean confidence | Binary Brier ↓ | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|
| `id_val` | 0, 3, 4 | 33,560 | 93.75% | 93.74% | 0.0469 | 0.36 pp |
| `val` | 1 | 34,904 | 87.64% | 92.53% | 0.0952 | 4.89 pp |

Accuracy fell by **6.11 percentage points** at hospital 1. Mean confidence fell by just **1.20 points** using the unrounded results. Binary Brier measures squared error in the predicted probability of class 1. ECE is the patch-count-weighted absolute gap between accuracy and mean predicted-class confidence across seven bins with edges at 50, 60, 70, 80, 90, 95, 99 and 100%.


#### High-confidence predictions

The stage 05 export contains 68,464 unique patch IDs. Stage 07 separates false negatives (FN) from false positives (FP) at two confidence levels. Each error rate uses all patches in its row as the denominator.

| Split | Confidence | Patches | FN | FP | Error rate |
|---|---|---:|---:|---:|---:|
| id_val | 95% to <99% | 7,898 | 149 | 47 | 2.48% |
| val | 95% to <99% | 7,344 | 343 | 239 | 7.92% |
| id_val | 99% to 100% | 16,026 | 66 | 8 | 0.46% |
| val | 99% to 100% | 15,945 | 453 | 127 | 3.64% |

### 3. Where the model missed positives

At hospital 1, **376 of 453** false negatives with confidence ≥99% came from slide 16. On that slide the model missed 376 of 2,502 actual positives in the confidence band (15.03%). On slide 13 it missed 5 of 5,738 (0.09%).

The review sampled 12 FN/TP pairs and 12 FP/TN pairs across slides. All 24 pairs in this run had a same-slide control. The panels show examples across slides, so their composition should not be used to estimate error prevalence.

![Missed positives paired with correctly classified positives](assets/08_review_high_confidence_errors/fn_vs_tp.png)

<details><summary>View false positives and their same-slide negative controls</summary>

![False positives paired with correctly classified negatives](assets/08_review_high_confidence_errors/fp_vs_tn.png)

</details>

### 4. How bright area relates to misses

Stage 09 measured the fraction of each original RGB patch with **all three channels ≥220/255**. Across all confidence levels, missed positives on slide 16 had a median bright area of **48.21%**, compared with **3.67%** for correctly classified positives. On slide 13 the corresponding medians were **0.07%** and **0.14%**.

![Patch coordinates showing true positives and false negatives on slides 16 and 13](assets/09_analyze_slide_error_patterns/positive_patch_maps.png)

![Cumulative distributions of bright area in correctly detected and missed positives](assets/09_analyze_slide_error_patterns/bright_area_distributions.png)

Stage 10 checked the other eight slides from hospital 1 using the same brightness definition. The table gives **missed positives / actual positives** for all confidence levels. An empty bin has no rate.

| Slide | 0–<10% bright | 10–<30% | 30–<50% | 50–100% |
|---|---:|---:|---:|---:|
| 16 · reference | 57/2,298 | 119/757 | 308/550 | 427/489 |
| 17 | 85/546 | 18/46 | 18/30 | 5/7 |
| 12 | — | 8/24 | 28/79 | 18/54 |
| 11 | 691/3,226 | — | — | — |

Slide 17 also showed increasing error rates with bright area, although its brightest bin contained only seven patches. Slide 12 stayed near 33–35% across its populated bins. Slide 11 alone accounted for **691 of 1,054 misses** across the eight remaining slides, all in the lowest brightness bin. Bright area describes a slide-specific association. Nearby patches share tissue context, and these results come from one development hospital and one model run.

![False-negative rates with counts for the eight remaining slides](assets/10_validate_brightness_error_patterns/remaining_slides.png)

<details><summary>View the same heatmap for reference slides 13 and 16</summary>

![Error counts and rates on the two reference slides](assets/10_validate_brightness_error_patterns/reference_slides.png)

</details>

### 5. Does opening the last residual block help?

Both models started from the stage 03 checkpoint and trained for one additional epoch on identical mini-batches. Adam updated the classifier at a learning rate of 0.001 in both arms. The second arm also updated `layer4` at 0.00001. Batch normalization running statistics stayed fixed. The table shows hospital 1 validation results for seed 42.

| Model | Accuracy | Sensitivity | False-positive rate | Brier ↓ | ECE ↓ |
|:--|--:|--:|--:|--:|--:|
| `baseline` | 87.64% | 86.50% | 11.21% | 0.0952 | 4.89 pp |
| `fc_only` | 88.01% | 85.58% | 9.56% | 0.0933 | 4.88 pp |
| `layer4_fc` | 90.52% | 91.46% | 10.41% | 0.0747 | 4.64 pp |

Opening the last block detected **1,026 additional positive patches** at the cost of **148 additional false positives** relative to head-only continuation. This yielded 878 more correct predictions on the same 34,904 patches.

![Seed 42 accuracy, sensitivity and false-positive rates for the three models](assets/11_compare_linear_probe_vs_layer4/20261130_092356_669873/validation_comparison.png)

### 6. Does the gain survive a change in batch order?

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

![Paired effects across three seeds and net corrections in fixed slide subgroups](assets/12_check_layer4_reproducibility/ddca683511606d13/paired_seed_comparison.png)

### 7. Does source-fitted temperature scaling transfer?

For each fine-tuned model, a single positive temperature was fitted by minimizing negative log-likelihood (NLL) on `id_val`, using log-odds reconstructed from the saved class-1 probabilities. That temperature was then applied to hospital 1. Each pair of values below shows **before → after** on `val`.

| Seed | Temperature | NLL ↓ | Brier ↓ | ECE ↓ (pp) | Errors at confidence ≥99% |
|--:|--:|:--|:--|:--|:--|
| 42 | 1.073 | 0.2998 → 0.2876 | 0.0747 → 0.0741 | 4.64 → 4.27 | 545 → 465 |
| 11 | 1.088 | 0.3271 → 0.3108 | 0.0794 → 0.0785 | 5.11 → 4.66 | 641 → 540 |
| 23 | 0.994 | 0.2851 → 0.2861 | 0.0741 → 0.0742 | 4.26 → 4.28 | 461 → 473 |

All three calibration metrics improved for seeds 42 and 11 and worsened slightly for seed 23. **Zero predicted labels changed.** The drop from 545 to 465 for seed 42 means 80 existing errors moved below 99% confidence. After scaling, the 95–99% bin still averaged about 97.5% confidence against 88.7–88.9% accuracy in all three runs.

![Source and hospital 1 reliability curves before and after scaling for all three seeds](assets/13_temperature_reliability.png)

### 8. Calibration on held-out patients

**Stage 14 asks whether labels from a new hospital help calibrate predictions for its other patients.** Hospital 1 has eight patients and ten slides. Each fold holds out one entire patient, including every slide from that patient. A fixed draw selects 512 distinct patches from the other seven patients. The first 128 form the smaller budget. The same patch IDs and evaluation folds are used for all three continuation seeds.

Each model is evaluated four ways on the same held-out patches: raw probabilities, the saved source temperature from stage 13, and two temperatures fitted by minimizing NLL on the target calibration samples. Accuracy stays identical across all four methods for every patient and seed. The question is how much probability the model assigns to the correct label.

#### Results by calibration budget

Each patient receives equal weight within a seed, then the three seeds receive equal weight. Stage 13 instead pooled all hospital 1 patches. Patient patch counts range from 1,275 to 10,404, so these two summaries answer different questions.

| Calibration | Mean patient NLL ↓ | Binary Brier ↓ | ECE ↓ | Signed gap at 95–<99% |
|---|---:|---:|---:|---:|
| Raw (`T = 1`) | 0.3440 | 0.08683 | 5.60 pp | +9.87 pp |
| Source temperature | 0.3338 | 0.08626 | 5.31 pp | +9.14 pp |
| Target · 128 patches | 0.2892 | 0.08405 | 4.60 pp | +2.39 pp |
| Target · 512 patches | **0.2846** | **0.08388** | **4.56 pp** | **+1.12 pp** |

The signed gap is mean confidence minus observed accuracy among predictions in the 95–<99% band. A positive value indicates overconfidence. Scaling changes which patches enter that band. Its smaller mean gap can also hide patients with gaps of opposite signs. The patient CSV gives the count and gap for each fold.

| Seed | Source NLL | Target 128 NLL | Target 512 NLL | Patients with lower NLL than source (128 / 512) |
|---:|---:|---:|---:|---:|
| 42 | 0.3181 | 0.2798 | 0.2748 | 5 of 8 / 5 of 8 |
| 11 | 0.3560 | **0.2978** | 0.3011 | 5 of 8 / 5 of 8 |
| 23 | 0.3272 | 0.2898 | 0.2778 | 4 of 8 / 5 of 8 |

![Patient-level differences in NLL relative to source calibration across three continuation seeds](assets/14_patient_nll.png)

*Each thin line follows one held-out patient. Below zero, that patient's NLL is lower than with the source temperature. The orange line gives each patient equal weight.*

Both target budgets reduced mean patient NLL in every seed. Moving from source calibration to 128 labels reduced NLL by **0.0446** on average. Adding another 384 labels reduced it by a further **0.0045**, with seed 11 favoring the smaller budget. At 512 labels, the same five patients improved in every seed. Patients `021`, `022` and `024` had higher NLL in all three. Patients `034` and `039` saw the largest average reductions (0.1550 and 0.1504). The mean therefore captures a real trade-off across patients.

The 128-label budget is a useful starting point for this hospital. Each fold used one fixed draw, so the results measure variation across continuation seeds and held-out patients but leave uncertainty about the choice of calibration patches. Stages 15 and 16 repeat the draws to measure this variation before selecting the hospital 2 protocol.

[Per-seed summary](results/14_calibration_summary.csv) · [Per-patient metrics and fitted temperatures](results/14_patient_metrics.csv) · [Ranked calibration patch IDs by fold](results/14_calibration_samples.csv)

### 9. Does a larger label budget help across repeated draws?

Stage 15 repeated the hospital 1 experiment **30 times per held-out patient**. Each draw supplied the same patches to all three models. The first 128 patches were also part of the 512-patch sample, allowing a paired comparison on identical evaluation patients.

| Seed | Mean NLL · 128 patches | Mean NLL · 512 patches | Draws where 128 beat source | Draws where 512 beat 128 |
|--:|--:|--:|--:|--:|
| 42 | 0.2756 | 0.2726 | 29/30 | 15/30 |
| 11 | 0.3046 | 0.2997 | 29/30 | 14/30 |
| 23 | 0.2828 | 0.2770 | 28/30 | 19/30 |

Moving from 128 to 512 labels reduced mean patient NLL from **0.2877 to 0.2831**. The typical paired difference was smaller. One draw, visible as the trough at draw 5, favored the larger budget in all three seeds. As a sensitivity check, omitting that draw reduces the mean advantage from 0.0046 to 0.0018. All 30 draws contribute to the reported results.

![Paired NLL differences for the two budgets and frequency of improvement for each hospital 1 patient](assets/15_patient_comparison.png)

[Per-seed comparison](results/15_comparison.csv) · [Results by draw](results/15_draw_metrics.csv) · [Patient metrics](results/15_patient_metrics.csv)

### 10. Which patients should supply the 128 patches?

Stage 16 compared drawing uniformly from the patch pool with drawing **18 or 19 patches from each of the seven available patients**. The uniform arm reused the exact 128-patch samples from stage 15.

| Seed | Uniform NLL | Patient-balanced NLL | Draws favoring balanced sampling |
|--:|--:|--:|--:|
| 42 | 0.2756 | 0.2750 | 13/30 |
| 11 | 0.3046 | 0.3011 | 15/30 |
| 23 | 0.2828 | 0.2789 | 15/30 |

Balanced sampling had the lower mean NLL across patients, draws and seeds (**0.2850 vs 0.2877**), which selected it for hospital 2. The margin depended on the draw. Omitting draw 5 in a sensitivity check reverses the order slightly (uniform 0.2847, balanced 0.2850). The final protocol used the full development results.

![Paired NLL differences between sampling designs and improvement over source calibration by patient](assets/16_patient_comparison.png)

[Sampling comparison](results/16_comparison.csv) · [Results by draw](results/16_draw_metrics.csv) · [Final protocol](results/16_final_protocol.json)

### 11. Does the selected protocol transfer to hospital 2?

Stage 17 fitted one temperature per continuation seed using **64 labeled patches each from patients `044` and `051`**. Every method was scored on the same **47,888 patches from seven other patients**. Each patient receives equal weight within a seed, and each seed receives equal weight in the table.

| Calibration | Mean patient NLL ↓ | Binary Brier ↓ | ECE ↓ | Signed gap at 95–<99% | Accuracy |
|:--|--:|--:|--:|--:|--:|
| Raw | 0.2604 | 0.07441 | 4.62 pp | +5.09 pp | 90.01% |
| Source temperature | 0.2555 | 0.07393 | **4.46 pp** | +4.39 pp | 90.01% |
| Target · 128 balanced patches | **0.2501** | **0.07348** | 6.30 pp | −1.48 pp | 90.01% |

Target calibration reduced mean NLL for seeds 11 and 23 and raised it for seed 42. The patient pattern was consistent across all three seeds. Patients **`042` and `052`** improved each time. Patients `040`, `041`, `045`, `046` and `048` had lower NLL with the source temperature.

![Hospital 2 NLL difference from source calibration for each held-out patient and continuation seed](assets/17_final_hospital.png)

*Below zero, the method assigned higher probability to the observed labels on average, as measured by NLL. Each panel shows the same seven patients.*

Patient `052` contributed 12,742 evaluation patches and had the largest improvement. Giving every patch equal weight makes the source-to-target change appear larger (0.3344 → 0.2998). As a sensitivity check, averaging equally over the six other patients gives **0.0211 higher** NLL with target calibration. The primary result includes all seven patients.

The target temperatures ranged from 1.89 to 2.19. They softened confidence enough to bring the signed gap in the 95–<99% band closer to zero, while ECE across all bins increased in every seed. Predictions can move between bins after scaling. This experiment supports a small average gain in NLL on this split, with substantial differences between patients.

[Final summary](results/17_final_summary.csv) · [Patient metrics and temperatures](results/17_patient_metrics.csv) · [Calibration and evaluation patch IDs](results/17_patient_split.csv.gz)

### 12. Post-hoc stability analysis

Stage 17 reports the final evaluation under the protocol selected at hospital 1. Stages 18–20 revisit the same hospitals to understand why a temperature fitted on 128 labels sometimes transfers poorly.

**Stage 18 · Sensitivity to the calibration pair.** Each of the 36 possible pairs of hospital 2 patients supplied 64 patches per patient. The other seven patients formed the evaluation set. Across 30 draws and three seeds, 21 pairs lowered mean patient NLL relative to source calibration. The original pair (`044`, `051`) improved in 26 of 30 draws. A few pairs produced large losses. In 13 of 3,240 fits, the model classified all 128 calibration patches correctly. Every one of those fits reached the minimum allowed temperature (about 0.00674), assigning extremely low probability to the true class on errors made elsewhere.

**Stage 19 · Stabilizing the fit at hospital 1.** A penalty on the squared difference between the target and source log-temperatures limits how far a small sample can move the temperature. With each evaluation patient excluded from penalty selection, all eight folds selected `λ = 0.01`. Compared with plain target calibration, mean patient NLL moved from **0.29435 to 0.29338**. The larger effect was on the worst observed NLL increase relative to source, which fell from **0.25771 to 0.18747**.

**Stage 20 · Replaying hospital 2 with the fixed penalty.** Both fits used the exact stage 18 calibration patch IDs. Each fit was scored on the same seven held-out patients, with equal weight per patient. Lower NLL is better.

| Calibration sample | Fits | Source NLL | Plain target NLL | Regularized target NLL |
|:--|--:|--:|--:|--:|
| All samples | 3,240 | **0.26171** | 0.41335 | 0.26364 |
| Zero calibration errors | 13 | **0.31678** | 36.10944 | 0.52756 |
| At least one calibration error | 3,227 | **0.26149** | 0.26955 | 0.26258 |

The penalty eliminated all 13 temperature-bound hits. Those fits accounted for about **95% of the total NLL reduction** from plain to regularized calibration. The worst observed patient-level increase above source NLL fell from **88.19 to 0.91**. On the exact stage 17 draw, regularization lowered NLL from **0.25015 to 0.24736**. Across all pairs, the source temperature still gave the lowest mean NLL.

![Hospital 2 patient-level NLL differences between regularized and plain target calibration across all pairs and on the original stage 17 draw](assets/20_regularized_temperature.png)

*Both panels use plain target calibration as their reference. Negative values favor regularization. The panels use different vertical scales.*

<details>
<summary>View the patient-pair heatmap and hospital 1 penalty comparison</summary>

![Hospital 2 heatmap of target minus source NLL for each calibration pair and evaluation patient](assets/18_patient_pair_heatmap.png)

![Hospital 1 patient-level differences and upper-tail losses before and after regularization](assets/19_temperature_stability.png)

</details>

[Pair sensitivity](results/18_pair_summary.csv) · [Hospital 1 stability](results/19_stability_summary.csv) · [Hospital 2 stability](results/20_stability_summary.csv) · [Original pair replay](results/20_original_pair.csv)

## Methodology

| Comparison | Unit and interpretation |
|:--|:--|
| Baseline and fine-tuning | Patch-level metrics on fixed validation splits. Paired comparisons follow the same patch IDs. |
| Slide brightness | Fraction of pixels with all three RGB channels at least 220/255. False-negative rates use actual positive patches as the denominator. |
| Temperature scaling | A positive temperature rescales the log-odds. NLL scores the probability assigned to the true class. Lower is better. |
| Hospital 1 target calibration | Hold out one patient per fold. Average metrics equally across patients, then across seeds. The 128-patch sample is nested in the 512-patch draw. |

Hospital 1 informed error analysis, model development and target calibration. Its eight patients recur across three continuations of a single initial checkpoint. The reported seed spread describes sensitivity to continuation training order. The 30 draws measure sensitivity to patch selection within these eight patients. At hospital 2, the budget and sampling rule were fixed before testing. The final result covers one calibration pair and seven evaluation patients shared across seeds.

## Analysis workflow

| Stage | Script in `baseline/` | Output |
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
| 14 | [`14_compare_source_target_calibration.py`](baseline/14_compare_source_target_calibration.py) | Patient-held-out metrics, ranked patch IDs, per-seed summary and NLL figure |
| 15 | [`15_repeat_target_calibration.py`](baseline/15_repeat_target_calibration.py) | Paired budget comparisons across 30 draws, patient metrics and sample IDs |
| 16 | [`16_compare_patient_sampling.py`](baseline/16_compare_patient_sampling.py) | Uniform vs patient-balanced sampling and the hospital 2 protocol |
| 17 | [`17_evaluate_final_hospital.py`](baseline/17_evaluate_final_hospital.py) | Final patient split, patient-level metrics, summary and figure |
| 18 | [`18_analyze_calibration_patient_pairs.py`](baseline/18_analyze_calibration_patient_pairs.py) | Patient-pair sensitivity, cached logits, sampled patch IDs and heatmap |
| 19 | [`19_stabilize_few_shot_temperature.py`](baseline/19_stabilize_few_shot_temperature.py) | Held-out penalty selection, stability summary and patient comparison |
| 20 | [`20_evaluate_regularized_temperature.py`](baseline/20_evaluate_regularized_temperature.py) | Paired replay, zero-error fit analysis and original stage 17 comparison |

## Run locally

Extract the labeled archive to `baseline/data/camelyon17_v1.0/` so that `metadata.csv` and `patches/` sit side by side. Install matching PyTorch and torchvision builds for your device and the dependencies in `baseline/requirements.txt`. The analysis scripts also use pandas, NumPy, Pillow and Matplotlib. The first training run downloads the ImageNet weights if they are absent from the local cache.

Run the scripts above in numerical order using **Run** in PyCharm, or run an individual script from the repository root, for example `python baseline/06_analyze_calibration.py`. Scripts 06–07 read the exported predictions. Scripts 08–10 also read the original metadata and patch images. None of stages 06–10 require model retraining.

Stages 11–12 require the original stage 03 checkpoint, the dataset and `settings.py`. Stage 11 writes each run under `results/11_compare_linear_probe_vs_layer4/<run>/`. Stage 12 reuses the saved seed-42 run and trains the other two seeds. If reproducing from a new stage 11 run, set `REFERENCE_RUN` in stage 12 to its folder name.

Stage 13 runs on CPU using NumPy, pandas, SciPy and Matplotlib. The `files` mapping at the top of the script points to the three recorded prediction CSVs. Update these paths when using your own runs. Its outputs are written directly to [temperature metrics](results/13_temperature_metrics.csv), [reliability bins](results/13_reliability_bins.csv) and [the PNG figure](assets/13_temperature_reliability.png).

Stage 14 also runs on CPU. It reads the same three prediction CSVs, the stage 13 temperatures and the original metadata. If your run folders differ, update `FILES` in the stage 14 script to match the stage 13 inputs. From the repository root, run:

```bash
python baseline/13_calibrate_layer4_temperature.py
python baseline/14_compare_source_target_calibration.py
```

The three stage 14 CSVs are written directly to `results/` and the figure to `assets/14_patient_nll.png`. In the sample manifest, ranks 1–128 reconstruct the smaller calibration set and ranks 1–512 reconstruct the larger one for each held-out patient.

Stages 15–16 run on CPU with the same prediction CSVs and metadata as stage 14. Keep `calibration_study.py` beside the numbered scripts. Stage 17 reads the protocol written by stage 16, the stage 03 checkpoint, the three Layer4 updates and the hospital 2 patch images. It checks restored weights against the saved validation predictions and can rebuild a missing update from the original training data.

```bash
python baseline/15_repeat_target_calibration.py
python baseline/16_compare_patient_sampling.py
python baseline/17_evaluate_final_hospital.py
```

Stage 18 uses the stage 17 split and metrics to verify the cached hospital 2 logits. On the first run it exports those logits using the stage 17 models. Stage 19 reads the hospital 1 validation predictions. Stage 20 runs on CPU using the stage 18 cache, sample IDs and metrics together with the stage 17 outputs and the penalty selected at hospital 1.

```bash
python baseline/18_analyze_calibration_patient_pairs.py
python baseline/19_stabilize_few_shot_temperature.py
python baseline/20_evaluate_regularized_temperature.py
```

## Repository structure

| Path | Contents |
|:--|:--|
| `baseline/` | Numbered Python scripts and shared settings |
| `baseline/data/` | Toy predictions and the extracted Camelyon17 dataset |
| `models/` | Saved model checkpoints |
| `results/` | Prediction exports, calibration tables and training runs |
| `assets/` | Reliability diagrams, tissue-patch panels, slide maps and patient comparisons |
| `reports/` | Worked example for the opening confidence experiment |
