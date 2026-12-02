# Senior review of the Swin V2 dermoscopy thesis

## 2 December 2026 follow-up

The 22-epoch Balanced Softmax experiment completed on the RTX 5070. The checkpoint selected at epoch 10 reached 77.76% balanced accuracy on validation. The comparison used the same 664 test images from 588 lesion groups as the original weighted-cross-entropy run. Training averaged 154.1 images/s and peaked at 9,208 MiB of PyTorch reserved memory. The two training recipes differ in both objective and duration. Their comparison does not isolate either change.

| Test metric | Original weighted CE | Balanced Softmax |
| --- | ---: | ---: |
| Overall accuracy | 80.57% | 79.97% |
| Balanced accuracy | 63.50% | 73.22% |
| Macro F1 | 0.6688 | 0.6770 |
| Macro AUROC | 0.9487 | 0.9375 |
| Melanoma recall | 58.57% (41/70) | 60.00% (42/70) |

The balanced-accuracy change was **+9.72 percentage points** (95% paired lesion-group bootstrap interval, +1.45 to +17.33). The interval for the overall accuracy change was -3.48 to +2.38 points. Recall increased from 3/9 to 6/9 for dermatofibroma and from 9/21 to 12/21 for actinic keratosis. Nevus recall declined from 398/447 to 378/447. The separate validation-selected melanoma threshold returned 64.29% sensitivity at 91.25% specificity on this test set. Frozen inference on the BCN-derived and Archive subsets yielded 42.72% and 54.20% balanced accuracy, with melanoma recall of 37.87% and 34.24%. Both external-subset melanoma recall estimates were lower than those of the original pilot. The findings remain exploratory on a reused pilot split.

The manuscript now leads with **rank-anchored evidence-gated fusion**. On 74 images from distinct lesion groups, the method preserved **444/444** specified highest- and lowest-ranked patch sets, compared with **259/444** for unconstrained EG-HAF. Rank-anchored fusion raised area-matched IoU from **52.74% to 53.75%** relative to Swin-TCAM (paired difference +1.01 points, 95% interval +0.44 to +1.68). The separate 28-pixel blur probe gave a difference of +0.0078 nats (95% interval -0.0103 to +0.0260). Post-LayerNorm Grad-CAM and the center prior achieved higher IoU. The result supports the specified intervention-set guarantee and a modest improvement over the neural map used in fusion. It does not establish broader faithfulness superiority.

The updated [real-image panel](paper/figures/rank_anchored_xai_gallery.png) includes correct and missed melanoma predictions. The predicted nevus map on the missed melanoma overlaps the lesion at 86.1% IoU. The labels and expert outlines make that failure visible. The [benchmark figure](paper/figures/rank_anchored_xai_benchmark.png) shows localization and off-grid perturbation estimates. The checkpoint, validation-selected comparison, per-image scores and exact anchor checks are in the run directory named `runs/rtx5070-balanced`.

**1 December 2026 · Major revision before top-tier journal submission**

The strongest paper here is a methodological audit of dermoscopy attribution. A fixed center prior scores well on conventional localization metrics, and a final LayerNorm tap can strongly shape some gradient maps. A fresh model reproduced the center-prior failure on paired crops and a modest improvement in localization from evidence gating. It did not reproduce a perturbation-score advantage over Grad-CAM. The fresh classifier's melanoma recall and cross-cohort performance also leave a substantial gap for a diagnostic application.

## Submission blockers

| Priority | Finding | Required evidence for submission |
| --- | --- | --- |
| P0 | **The original 4,500-image sample cannot serve as independent classifier testing.** The training notebook consumes the public augmented HAM10000 directory. The upstream generator reserves 17% of single-image lesions for validation and copies the rest into training. Under that published split, at most 938 of 10,015 original images are withheld from training. At least 3,562 of the 4,500 evaluation images would consequently be training images if the downloaded release follows the published generator. The actual file-level training manifest is missing. The 92.64% validation accuracy and 90.21% balanced accuracy on the legacy audit sample cannot resolve this overlap. | Build immutable development, validation, calibration and test manifests from the complete source metadata. Group by patient when available, otherwise by lesion and verified image duplicates. Freeze the evaluation cohort before augmentation, tuning or calibration. Publish counts and hashes by group and partition. |
| P0 | **The external analysis mixes frozen inference and transductive adaptation.** The cohort definitions use numeric ISIC IDs in the ISIC 2019 challenge training set. A local `train-metadata.csv` contains dummy patient IDs. AdaBN and EM use evaluation-wide inputs. Step I uses AdaBN, EM and dihedral averaging without the LayerNorm adaptation from H. SCC and unknown diagnoses are excluded, and the 420-image BCN sample is nested within the larger subset. | Verify dataset and center membership with official metadata. Audit patient, lesion and near-duplicate overlap. Compare frozen performance, adaptation on a disjoint unlabeled target set and transductive adaptation as distinct estimands. Report coverage and excluded labels. Do not count the balanced subset as a separate external site. |
| P0 | **Two geometry errors affect the historical XAI comparisons.** RGB parity preprocessing can crop the field of view while the reference mask skips that crop. The 338 original images and 175 eligible crops are different denominators. The original code also switched the attribution target when the model's argmax changed. | Recompute on aligned image–mask transforms with a fixed target across views and an analysis of paired examples. Report crop failure, lesion size, displacement, class changes and selection effects. For the primary test, add translations that preserve scale and a centered control with the same field of view. |
| P1 | **The mathematical claim was broader than the derivation.** Swin V2 uses residual post-normalization inside its blocks. The exact factor is for gradients entering the final LayerNorm, and the tokenwise term multiplying it can vary. The original derivation also replaced the learned nonlinear classifier with a linear head. | Keep the exact Jacobian and state the approximation separately. Run a factorial ablation of tap position, gradient pooling, target score and Stage-3 fusion across multiple seeds and backbones. Include a post-norm Grad-CAM control with the same log-odds target. |
| P1 | **The gate controls pointwise attenuation of an input attribution.** A marker may still move down the saliency ranking. A flat neural map with a nonzero floor can inherit the gate's pattern. The correlation theorem assumes a shared gate. The stored audit contains 1,107 rows across three gate settings, with 369 per setting, 117 zero-gate rows and 76 bounds at or above the trivial limit of 2. | Report conditional bound coverage, tightness, failure cases and absolute changes. Compare fixed and prediction-dependent gates, floor-only maps, class-independent gates and several controlled marking artifacts. |
| P1 | **The clinical prior is a proxy.** The code uses border-connected dark components, black-hat hair detection, Telea inpainting, LAB color classes, texture heuristics and agreement between Otsu and GrabCut. Its quality score does not use dermatologist assessment. The manuscript originally described different operations. | Compare detected structures with blinded dermatologist annotations and report agreement and failure modes. Audit segmentation separately with aligned masks and compare to established segmentation baselines. |
| P1 | **Saliency localization and perturbation answer different questions.** The historical box-blur SRG uses class log-odds and synthetic masking. The cited p-value of approximately `1.77e-44` for EG-HAF versus Swin-TCAM IoU was raw. Its Holm-adjusted value was `8.83e-44`. The historical EG-HAF versus Swin-TCAM SRG adjusted p-value was 0.635. Neither historical TOST established equivalence. | Prespecify the primary endpoint, contrasts, clinically or scientifically justified margins and multiplicity family. Estimate paired effect sizes and confidence intervals at lesion or patient level. Run several perturbation sizes and credible replacements. Include data-label randomization, post-norm baselines, Integrated Gradients, and a perturbation-based method under the same target and compute budget. |
| P1 | **Discrimination, calibration and threshold decisions were conflated.** The legacy parity BCTS row improves ECE from 19.58% to 1.75%, while reducing argmax melanoma recall from 83.20% to 64.60%. Threshold policy variants change decisions while retaining the same probability calibration. | Freeze the operating point using a distinct calibration split. Report AUROC, AUPRC, calibration plots, Brier score, NLL and sensitivity and specificity with confidence intervals. Include subgroup counts and uncertainty by site, acquisition and available demographic variables. |
| P2 | **The repository has evidence-generation gaps.** Root runners and Kaggle notebooks describe the legacy CG-HAF recipe. The manuscript uses newer EG-HAF artifacts. Some CSVs lack case IDs, dataset hashes, checkpoint IDs and exact commands. The default 40 images per class cannot produce the historical 338-image XAI table without a different invocation. Some numerical significance claims cannot be regenerated from the aggregate CSVs alone. | Archive one executable pipeline and exact dependency versions, split manifests, checkpoint hashes, per-case predictions and attribution results, and a script that generates the final tables directly from those data. Review the final disclosures and reporting checklist with coauthors. |

The distinction between image and lesion counts matters for the HAM10000 collection, which includes multiple views of lesions and documented duplicate images with separate lesion IDs. The ISIC 2019 challenge training download aggregates HAM10000, BCN_20000 and MSK data. The primary sources for these two issues are the [HAM10000 data-quality audit](https://doi.org/10.1038/s41597-025-04382-5), [ISIC challenge data documentation](https://challenge.isic-archive.com/data/), and [upstream augmentation and split code](https://github.com/utkarsh231/Balanced-Skin-Cancer-MNIST-HAM-10000-Dataset/blob/main/augmentation.py).

## Fresh RTX 5070 pilot

The run started from torchvision ImageNet-1K weights and trained all Swin V2-B layers with the repository's seven-class head. I used the local 4,500-image subset because the complete row-aligned HAM10000 lesion metadata was unavailable. I did not infer lesion IDs from ISIC image numbers. Stratification used diagnosis at group level and merged byte-identical decoded RGB images before assigning partitions. There were zero shared lesion IDs and zero shared computed groups across the pilot partitions. The split uses a previously explored dataset subset. Patient links and a comprehensive near-duplicate audit remain pending.

| Partition | Images | Lesion groups |
| --- | ---: | ---: |
| Train | 3,145 | 2,741 |
| Validation | 691 | 588 |
| Test | 664 | 588 |

The checkpoint was selected at epoch 8 of 10 by validation balanced accuracy (71.71%). Test intervals use 2,000 stratified lesion-group bootstrap draws and image-level scoring.

| Metric | Test estimate | 95% interval |
| --- | ---: | ---: |
| Accuracy | 80.57% | 77.27–83.61% |
| Balanced accuracy | 63.50% | 56.71–71.16% |
| Macro F1 | 0.6688 | 0.5991–0.7343 |
| Macro AUROC, one-vs-rest | 0.9487 | 0.9292–0.9649 |
| Melanoma recall | 58.57% (41/70) | 45.95–70.59% |

Nevus was the most frequent test diagnosis, with 447 of 664 images and 89.04% recall. Dermatofibroma recall was 33.33% on nine images, and AKIEC recall was 42.86% on 21 images. The class imbalance and small rare-class test sizes make the overall accuracy a poor summary of clinical utility. The results cannot be directly ranked against the legacy checkpoint's different, potentially overlapping protocol.

### Attribution rerun

The new benchmark used 78 class-stratified test images from 72 lesion groups and nine methods. It saved all per-image metrics, kept the original predicted class fixed across views and averaged images per lesion group before paired inference. Thirty-eight images from 36 groups were eligible for the off-center crop. The fixed center Gaussian's area-matched IoU fell from 60.32% on the matched original images to 26.53% on the crops. Cropping changes scale and context as well as location.

| Original-view method | Area-matched IoU | Box-blur SRG |
| --- | ---: | ---: |
| Center Gaussian | 66.53% | 1.329 nats |
| CSM-v2 alone | 52.21% | 1.440 nats |
| Stage-4 Grad-CAM | 50.61% | 1.889 nats |
| Swin-TCAM | 48.14% | 1.898 nats |
| EG-HAF | 49.87% | 1.923 nats |
| Grad-CAM with the same gate | 52.34% | 1.896 nats |

The gate added 1.73 percentage points of original-view IoU over Swin-TCAM (Holm-adjusted `p=1.96e-8`). The pilot did not show a box-blur SRG advantage over Swin-TCAM or Stage-4 Grad-CAM (adjusted `p=1.0` in both comparisons). It also did not show an IoU advantage over Grad-CAM. The small localization gain and the paired center control are defensible results to test in a confirmatory study.

### Frozen checkpoint on ISIC 2019 subsets

The frozen pilot checkpoint used raw RGB preprocessing and the seven-class argmax decision. Image IDs were disjoint from the source manifest. Cross-site lesion linkage remains unverified, so these are exploratory image-subset results.

| Subset | Images | Accuracy | Balanced accuracy | Macro AUROC | Melanoma recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCN-derived | 11,982 | 50.68% | 37.24% | 0.8134 | 44.63% |
| Archive | 2,903 | 67.96% | 56.43% | 0.7878 | 36.59% |

### GPU throughput and memory

The main engineering run used BF16 autocast, fused AdamW, channels-last inputs and model weights, TF32 where supported, and a GPU-resident uint8 image cache. Batched CUDA transforms eliminated per-step JPEG decoding and host image transfers. Memory statistics below are allocator peaks during the batch sweep and include the cached image tensors.

| Microbatch | Measured throughput | Peak torch reserved VRAM |
| ---: | ---: | ---: |
| 8 | 46.0 images/s | 3,690 MiB |
| 16 | 106.5 images/s | 5,412 MiB |
| 24 | 144.2 images/s | 7,048 MiB |
| 32 | 146.9 images/s | 8,894 MiB |
| 40 | CUDA out of memory | — |

Batch 24 was within 1.8% of batch 32's measured throughput and reserved 1,846 MiB less. The 10 eager epochs averaged 117.3 images/s for training batches. CUDA peaked at 6,770 MiB allocated and 7,572 MiB reserved in the main run. One-second device samples collected during training batches averaged 75% utilization and reached 96%. Whole-device memory reached 9,383 MiB and the sensor reached 73°C. NVIDIA's samples measure whole-device busy time and include desktop activity on this Windows GPU. The benchmark does not establish 100% sustained utilization.

A second ten-epoch run used CUDA Graph replay at batch 24 with the same split, seed and epoch schedule. It reached **152.0 images/s**, up 29.5% from eager training. Its train phases totaled 206.9 seconds, down from 268.1 seconds. Across 207 one-second training samples, mean utilization was **93.3%**, median utilization was **100%**, and 145 samples reached 100%. The highest torch reserved memory was 10,268 MiB, and whole-device memory peaked at 11,729 MiB. The replay run traded VRAM for a higher launch rate. Its model reached 81.78% accuracy, 66.72% balanced accuracy and 52.86% melanoma recall on the same pilot test groups. These are two implementations run against the same groups, with numerical differences in training. The attribution and ISIC analyses above used the original eager checkpoint. The second run and its telemetry summary are under `runs/rtx5070-graph`.

The current Graph trainer releases unused allocator blocks between the warm-up, capture and evaluation phases. A three-epoch check at batch 24 sustained **146.4 images/s** and peaked at **7,996 MiB reserved**, down 22.1% from the initial Graph run. The check included a full forward and backward pass, validation, checkpoint selection and one final test pass. Its shorter learning-rate schedule is for engineering verification. The artifacts are under `runs/rtx5070-memory-check`.

## Priority sequence for the paper

1. Obtain original HAM10000 metadata and image provenance. Add verified duplicate pairs and subject identifiers wherever available. Lock external source membership and a disjoint test set with enough melanoma and rare-class groups to estimate the chosen endpoints.
2. Run three predeclared seed replicates with the same development and test groups. Include an established CNN, Swin V2-B, and a second transformer with a materially different normalization layout. Use source validation for model selection and a separate calibration cohort for thresholds.
3. Freeze two primary XAI comparisons. Compare EG-HAF against Swin-TCAM for paired mask localization and compare Swin-TCAM against matched post-LayerNorm Grad-CAM for class and parameter sensitivity. Report lesion-grouped effects and intervals. Treat close SRG and failed superiority tests as informative outcomes.
4. Validate the anatomy prior and engineered shortcuts in a second cohort. Prespecify mask alignment, placement perturbations, false positives, lesion-area eligibility and subgroup slices. Report failure montages as part of the result.
5. Generate the paper from the final frozen measurements. Keep calibration and adaptation as secondary analyses in this submission. Add data-source dates, cohort flow, ethics or exemption determination from the institution, reproducibility and artifact availability, and the reporting items relevant to the intended study. Use [CLAIM 2024](https://pubs.rsna.org/doi/10.1148/ryai.240300) and [TRIPOD+AI](https://www.bmj.com/content/385/bmj-2023-078378).

## Reproduction and artifacts

The main entry point is `python -m scripts.train_rtx5070` from the repository root. Use a Python 3.12 environment with CUDA-enabled PyTorch supporting `sm_120`. The local Microsoft Store Python executable linked by `.venv` was inaccessible in the session. The run used the installed uv-managed Python with the project's existing `.venv\Lib\site-packages`. The original ImageNet weights were already cached.

```powershell
python -m scripts.train_rtx5070 --metadata data/ham10000/HAM10000_metadata.csv --images data/external_isic2019/extracted/train-image/image --run-dir runs/ham10000-full-seed42
python -m scripts.run_xai_benchmark_v2 --run-dir runs/rtx5070-pilot --per_class 12
python -m scripts.run_external_tta --run-dir runs/rtx5070-pilot --cohort bcn
python -m scripts.run_external_tta --run-dir runs/rtx5070-pilot --cohort archive
```

Supply the complete metadata before running the first command. For a confirmatory study, also supply a reviewed `--duplicate-pairs` CSV with `image_id_a` and `image_id_b` columns and audit the selected image files against their canonical sources. The training command refuses a partial dataset unless `--allow-subset` is explicit. The pilot data, checkpoint and outputs are under `runs/rtx5070-pilot`. The training sweep, history, model-selection result, split, logits and bootstrap intervals are saved alongside the XAI and ISIC subset results.

The revised [LaTeX source](paper/main.tex) and [21-page PDF](paper/main.pdf) distinguish the legacy audit from the new evidence. The rebuilt PDF was checked for the revised metrics, bibliography, architecture diagram, tables and XAI figures.

Verification covered Python syntax for all 40 source files, rectangular CSV structure for 34 historical outputs, and the manuscript's citation keys, references and image inputs. Runtime checks covered image–mask geometry, numerical equivalence of the separable box blur, strictly disjoint pilot group IDs, checkpoint loading and expected row counts for the new attribution and frozen cohort outputs.
