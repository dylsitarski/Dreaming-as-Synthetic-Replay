# Progress log

The professor asked to be kept updated on what we have tried and which references we are using. Add the newest entry at the top.

## 2026-12-16: Label-only controls for the label-noise inverted U
- Question: recombination strength sets both how much of the image is replaced and how soft its label is, and soft labels are known to resist label noise. Is the inverted U with wrong labels only an effect of softer labels? Two controls keep the images unchanged and change only the label, at strengths 0.1–1.0 on the same 8 noisy wake models (rho 0.5, fresh Adam, 20 epochs; strength 0 is the shared clean continuation):
  - label only (`patch_recombine_label_only`, `configs/dream_fmnist_noisy20_recombine_label_only.yaml`): the exact soft labels of the recombination dream (same random draw), on the original images;
  - smoothing (`label_smoothing`, `configs/dream_fmnist_noisy20_recombine_smooth.yaml`): target (1 − s)·one-hot + s/10, on average as soft as a recombination label of strength s (own-class weight 0.91/0.69/0.10 vs. 0.91/0.68/0.09 at s = 0.1/0.35/1.0).
- Results (`experiments/compare_label_controls.py`): change in test accuracy against each seed's wake model (76.01), mean of 8 seeds; recombination − control (seeds where recombination is higher, sign-flip p):

  | strength | recombination | label only | smoothing | recomb. − label only | recomb. − smoothing |
  |---|---|---|---|---|---|
  | 0.1 | +1.54 | −0.47 | −0.65 | +2.01 (8/8, 0.008) | +2.19 (8/8, 0.008) |
  | 0.2 | +2.08 | −0.40 | −0.42 | +2.48 (8/8, 0.008) | +2.50 (8/8, 0.008) |
  | 0.35 | +2.16 | −0.27 | −0.16 | +2.43 (8/8, 0.008) | +2.32 (8/8, 0.008) |
  | 0.5 | +1.76 | −0.27 | −0.07 | +2.03 (8/8, 0.008) | +1.83 (7/8, 0.016) |
  | 0.75 | +0.93 | −0.27 | −0.13 | +1.20 (7/8, 0.031) | +1.06 (8/8, 0.008) |
  | 1.0 | +0.72 | +0.05 | −0.19 | +0.67 (7/8, 0.20) | +0.90 (6/8, 0.055) |

- Reading: softer labels alone give no gain at any strength and no peak (peak − strength 1.0: +0.00 for label only, +0.12 for smoothing, p 0.55), while recombination rises and falls (+1.44, 8/8, p 0.008). The inverted U with wrong labels needs the mixed images. With the clean-label control (the same collages with their original labels lower accuracy), the gain needs both: mixed real images and labels that describe the mixture. Not yet tested with wrong labels: mixed images with their original (possibly wrong) labels.

## 2026-12-14: Recombination strength sweep with 20% wrong labels (inverted U)
- Question: the original hypothesis was an inverted U, with test accuracy rising and then falling as dream strength increases. On clean labels it was weak. Does it show where overfitting costs accuracy? Patch recombination (labels mixed by area, rho 0.5, fresh Adam, 20 epochs) at strengths 0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0 on the 8 noisy wake models (`configs/dream_fmnist_noisy20_recombine_strength.yaml`), `OMP_NUM_THREADS=3`, about 42 minutes in three lanes.
- Check: strength 0 and 0.35 reproduce `dream_fmnist_noisy20_continue` and `dream_fmnist_noisy20_recombine` exactly.
- Results: test accuracy (%), mean ± sd of 8 seeds; change from each seed's wake model (76.01) (seeds better, sign-flip p); test ECE; clean-label sweep (`dream_fmnist_recombine_rerun`, wake 85.55) for comparison:

  | strength | noisy: test acc | noisy: vs wake | noisy: val acc | noisy: ECE % | clean: vs wake |
  |---|---|---|---|---|---|
  | 0.0 | 75.92 ± 0.73 | −0.10 (4/8, 0.53) | 76.50 | 17.1 | +0.05 (4/8, 0.36) |
  | 0.1 | 77.55 ± 0.87 | +1.54 (7/8, 0.016) | 78.17 | 3.2 | +0.21 (6/8, 0.14) |
  | 0.2 | 78.09 ± 0.85 | +2.08 (8/8, 0.008) | 78.74 | 2.2 | +0.24 (7/8, 0.055) |
  | **0.35** | **78.18 ± 1.05** | **+2.16 (8/8, 0.008)** | **78.81** | 2.5 | **+0.36 (6/8, 0.031)** |
  | 0.5 | 77.78 ± 1.06 | +1.76 (7/8, 0.016) | 78.15 | 4.9 | +0.18 (5/8, 0.22) |
  | 0.75 | 76.95 ± 0.56 | +0.93 (6/8, 0.031) | 77.42 | 7.9 | +0.04 (6/8, 0.85) |
  | 1.0 | 76.73 ± 0.82 | +0.72 (6/8, 0.031) | 77.32 | 9.0 | +0.08 (5/8, 0.31) |

- Noisy labels: 0.1 − 0 = +1.64 (7/8, p 0.016); 0.2 − 0.1 = +0.54 (5/8, p 0.06); 0.35 − 0.2 = +0.08 (p 0.85); 0.5 − 0.35 = −0.40 (2/8, p 0.28); 0.75 − 0.5 = −0.83 (1/8, p 0.023); 1.0 − 0.75 = −0.22 (p 0.41). Peak (0.35) − 1.0 = +1.44 (8/8, p 0.008); on clean labels +0.28 (7/8, p 0.07). Validation picks 0.35 in both. The mislabeled training images stay fitted at every strength (99.3–100%).
- Reading: with wrong labels the hypothesized inverted U is clear: a sharp rise from 0 to 0.1–0.2, a plateau at 0.2–0.35, and a fall to 1.0. Calibration error shows the same shape in reverse (minimum at 0.2). Even the strongest dreams stay above no dreams (+0.72), so too much distortion shrinks the gain rather than reversing it. The best dreams still stay below distortion before clean training (80.65 for CutMix) and early stopping (82.07).
- New figure: `report/figures/strength.pdf` (`strength_figure` in `experiments/make_report_figures.py`).

## 2026-12-14: Label noise (20% wrong training labels)
- Question: on clean labels the wake model's test accuracy never falls, so overfitting costs little accuracy and the dream gains are small. Do the dreams help more when overfitting does cost accuracy? 20% of training labels (400 of 2,000) flipped to a random other class (`label_noise: 0.2`, fixed per seed); images, validation and test labels unchanged. 8 seeds, `OMP_NUM_THREADS=3`, run with `experiments/run_label_noise.py`, compared with `experiments/compare_label_noise.py`.
- Wake model (`configs/baseline_fmnist_noisy20.yaml`): test accuracy peaks at 81.58% (epoch 6) and falls to 76.01% at epoch 60 (−5.57); train accuracy on the given labels reaches 100%. Early stopping at the best validation epoch: 82.07%, +6.06 over the final model (8/8, p 0.008).
- Results: final test accuracy (%), mean ± sd of 8 seeds; change from wake (seeds better, p); % of the 400 mislabeled training images predicted as their given (wrong) label:

  | arm | test acc | vs wake | wrong labels fitted |
  |---|---|---|---|
  | wake, 60 epochs | 76.01 ± 0.70 | | 100.0 |
  | wake + 20 clean (fresh Adam) | 75.92 ± 0.68 | −0.10 (4/8, 0.53) | 100.0 |
  | plain, 80 epochs | 75.89 ± 0.62 | −0.13 (3/8, 0.09) | 100.0 |
  | wake + recombination dreams 0.35 | 78.18 ± 0.98 | +2.16 (8/8, 0.008) | 99.3 |
  | wake + late CutMix dreams 0.2 | 78.42 ± 0.67 | +2.41 (8/8, 0.008) | 99.8 |
  | wake + elastic dreams 0.2 | 75.90 ± 1.45 | −0.11 (2/8, 0.84) | 98.9 |
  | elastic 60 + 20 clean | 79.54 ± 0.39 | +3.52 (8/8, 0.008) | 100.0 |
  | CutMix 60 + 20 clean | 80.65 ± 0.52 | +4.63 (8/8, 0.008) | 100.0 |

- Check: the 80-epoch plain runs match the wake models at epoch 60.
- Reading: the mixing dreams gain about 2.2–2.4 points instead of about 0.3 on clean labels, so the small clean-label gains look like a consequence of overfitting costing little accuracy there. The ranking is unchanged: distortion before clean training is best, elastic dreams do nothing, and every arm stays below early stopping (82.07). No arm unlearns the wrong labels (≥98.9% still fitted), probably because half of each dream batch is clean data with the same wrong labels; the gain is in behavior on new images, not in undoing memorization.
- Limits: one noise rate, uniform random (symmetric) noise.

## 2026-12-14: Order with the amount of distortion matched (20 distorted + 60 clean)
- Question: the reverse-order runs (60 distorted, then 20 clean) have three times as many distorted epochs as the dream runs (60 clean, then 20 distorted), so "before is better" mixes order with amount. With the amount matched, is before still better? 20 distorted epochs, then 60 clean with the same optimizer, 8 seeds, `OMP_NUM_THREADS=3`: CutMix (alpha 1.0, half the batches; `configs/baseline_fmnist_cutmix_20_then_clean.yaml`) and elastic warps (strength 0.2, rho 0.5; `configs/baseline_fmnist_elastic_20_then_clean.yaml`).
- Results: test accuracy (%), mean of 8 seeds; changes are paired (seeds better, sign-flip p):

  | distortion | dream order: 60 clean + 20 distorted | **20 distorted + 60 clean** | 60 distorted + 20 clean |
  |---|---|---|---|
  | elastic 0.2 | 85.34 | **85.94**: +0.60 vs dream order (8/8, p 0.008); −0.57 vs 60 + 20 (0/8, p 0.008) | 86.51 |
  | CutMix | 85.84 (late CutMix dreams, fixed box 0.2) | **86.22**: +0.38 vs dream order (6/8, p 0.03); −0.74 vs 60 + 20 (0/8, p 0.008) | 86.96 (same optimizer, alternating run with 1 cycle) |

- Both also beat 60 plain + 20 clean epochs (85.60): CutMix +0.63, elastic +0.34, all 8 seeds. At epoch 20, before the clean phase, they are at 85.11 (CutMix) and 84.74 (elastic).
- So order matters on its own: with the same 20 distorted epochs, putting them first is better. It explains about half of the old gap for elastic (0.60 of 1.17) and about a third for CutMix (0.38 of 1.12); the rest is the larger amount of distortion. The CutMix dream-order arm is not an exact match (a box of fixed size, fresh optimizer).

## 2026-12-14: Fraction of each batch kept clean (rho)
- Question: every dream and distorted-then-clean run kept half of each batch clean (rho 0.5), a fixed choice that was never tuned. Do the results depend on it? Two sweeps, 8 seeds, strengths fixed at their rho-0.5 validation choices: patch-recombination dreams (strength 0.35) at rho 0, 0.25, 0.5 and 0.75 (`configs/dream_fmnist_recombine_rho.yaml`), and elastic warps (strength 0.2) for 60 epochs then 20 clean at rho 0, 0.25 and 0.75 (`configs/baseline_fmnist_elastic_then_clean_rho.yaml`; rho 0.5 is the existing `baseline_fmnist_elastic_then_clean` run). `OMP_NUM_THREADS=3`; a seed-0 rerun of the elastic rho-0.5 run reproduced it exactly (86.61%).
- Results: test accuracy (%), change against the wake model (85.55%) with seeds better and sign-flip p, and mean validation accuracy:

  | rho (fraction clean) | 0 (all dreamed) | 0.25 | 0.5 | 0.75 |
  |---|---|---|---|---|
  | recombination dreams | 85.14, −0.41 (1/8, p 0.03) | 85.89, +0.34 (7/8, p 0.07) | 85.86, +0.30 (7/8, p 0.02) | 85.75, +0.20 (6/8, p 0.17) |
  | recombination, val | 85.84 | 86.63 | 86.61 | 86.64 |
  | elastic 60, then 20 clean | 86.19, +0.64 (8/8) | 86.55, +1.00 (8/8) | **86.51, +0.96 (8/8)** | 86.41, +0.86 (8/8) |
  | elastic then clean, val | 86.79 | 87.15 | **87.21** | 87.08 |

- Dreaming every image (rho 0) is worse in both: recombination then lowers test accuracy, and elastic-then-clean is 0.31 below rho 0.5 (1/8 seeds better, p 0.02; 0.82 lower before the clean phase). Between 0.25 and 0.75 nothing changes: elastic-then-clean differs from rho 0.5 by +0.05 and −0.09 (p 0.43 and 0.41), and validation picks rho 0.5. For recombination, validation is flat (86.61–86.64).
- So keeping some clean images in each batch matters, but how many does not, and the conclusions drawn at rho 0.5 hold across 0.25–0.75.
- Note: the rho-0.5 recombination arm gives +0.30, not the +0.36 of the 12-08 rerun. Seeds 0–2 start from the same wake models as that run; for seeds 3–7, the wake test accuracies it recorded differ from the current checkpoints by 0.03–0.09 points, so it started from slightly different wake models (most likely an earlier training of those seeds). Every comparison in the table is paired within this sweep.

## 2026-12-13: Single-class scarcity, replication on sneaker and bag
- Question: does the ankle-boot timing effect (entry below) hold for another class with close relatives (sneaker, class 7: ankle boot and sandal) and fail for another class without one (bag, class 8)? Same design as for ankle boot and trouser, 8 seeds, 20 rare-class training images: wake, +20 clean oversampled, late elastic dreams (with and without 20 clean epochs after), and elastic during training ending distorted or clean (`configs/*_fmnist_rare_{sneaker,bag}*.yaml`).
- Results: rare-class test accuracy (%), mean of 8 seeds:

  | rare class | wake | +20 clean, oversampled | during, ends distorted | late, ends distorted | during, ends clean | late, ends clean |
  |---|---|---|---|---|---|---|
  | sneaker | 66.8 | 70.1 | 68.0 | **71.9** ± 7.3 | 67.9 | 68.8 |
  | bag | 74.6 | 78.6 | 80.9 | 81.7 | **84.4** | 83.1 |

- Sneaker goes the same way as ankle boot, but weaker and noisier: late beats during by +3.9 when both end distorted (7/8 seeds, p 0.13) and by +0.9 when both end clean (p 0.56); late dreams beat the clean control by only +1.8 (p 0.52). Bag shows no timing effect (+0.8 and −1.3, not significant); for bag, warping during training and then ending clean is best, and the clean ending raises its recall (+3.5, 8/8, p 0.008).
- Ending clean raises overall accuracy for every class (+0.6 to +1.2 for the late arm, 8/8 seeds each).
- So the timing effect is clear for ankle boot only, repeats in direction for sneaker, and is absent for both classes without relatives. It is reported as a hypothesis, not a finding. Figure: `experiments/make_report_figures.py` writes `rare_class.pdf`.

## 2026-12-13: Single-class scarcity, separating "late" from "ends on distortion"
- Question: in the entry below, the late elastic dreams end on distorted training, while the during-training control ends on 20 clean epochs. How much of the 8.3-point ankle-boot gap is the ending? Two new arms per rare class, 8 seeds, rare class oversampled throughout: the control without its clean phase (elastic + oversampling for 80 epochs; `configs/baseline_fmnist_rare_{boot,trouser}_elastic_oversampled.yaml`), and the late dreams followed by 20 clean epochs (new `dream.clean_epochs` in `run_dream.py`; `configs/dream_fmnist_rare_{boot,trouser}_elastic_then_clean.yaml`, 100 epochs in all). Epoch 80 of the second arm reproduces the dream arm exactly on every seed, a check of the new code.
- Results: rare-class test accuracy (%), with overall test accuracy (%) in brackets. Each cell compares one ordering with one ending:

  | rare class | ends on distortion: during training (80) | ends on distortion: late dreams (80) | ends clean: during training (60 + 20) | ends clean: late dreams (80 + 20) |
  |---|---|---|---|---|
  | ankle boot | 81.3 ± 5.7 (84.36) | **86.0** (84.54) | 77.7 (85.22) | 80.6 (85.17) |
  | trouser | **93.9** (85.22) | 93.4 (85.09) | 92.8 (**86.18**) | 92.2 (86.02) |

- The ending explains about half of the gap. A final clean phase costs the rare class in both orders (ankle boot −5.3 after the dreams, 7/8 seeds worse, p 0.02; trouser −1.2, p 0.06) and raises overall accuracy by about 1 point (the common classes). Ending on distortion is a trade: better rare class, worse common classes.
- With the ending matched, late still helps ankle boot: +4.7 over the during-training arm when both end distorted (6/8 seeds, p 0.06), +3.0 when both end clean (6/8, p 0.03; the late arm has 20 more epochs). For trouser, timing does nothing at either ending (−0.4 and −0.6, not significant).
- So a timing effect for the rare class with close relatives survives the confound, at about 3–5 points instead of 8, with p-values of 0.03–0.06 from one rare class of each kind. It is the strongest evidence in the project that a dream phase does something augmentation does not, and it is still thin: it needs another class with relatives (sneaker, sandal, or shirt with T-shirt/pullover/coat) and another class without (bag) before it can be called a pattern.

## 2026-12-13: Single-class scarcity, timing control (oversampling during training)
- Question: in the entry below, late elastic dreams with the rare class oversampled beat every other arm on the rare class, but the distorted-then-clean arms never oversampled it. Is the gain from doing it late (a dream phase), or just from showing the rare class often and distorted? New option `train.oversample` in `run_baseline.py` (oversampling in every epoch, augmented and clean). Two controls per rare class, 8 seeds, same splits: elastic 0.2 on half of each batch for 60 epochs, then 20 clean epochs, oversampled throughout (`configs/baseline_fmnist_rare_{boot,trouser}_elastic_then_clean_oversampled.yaml`); and 80 plain epochs, oversampled throughout (`configs/baseline_fmnist_rare_{boot,trouser}_oversampled.yaml`).
- Results: rare-class test accuracy (%) and overall test accuracy (%); the changes are against the late elastic dreams with oversampling (seeds that improved, exact sign-flip p):

  | arm | ankle boot | vs late dreams | overall | trouser | vs late dreams | overall |
  |---|---|---|---|---|---|---|
  | wake 60 (no oversampling) | 77.8 | −8.1 (0/8, p 0.008) | 84.10 | 90.3 | −3.1 (0/8, p 0.008) | 85.04 |
  | plain 80, oversampled | 79.9 | −6.1 (1/8, p 0.016) | 84.42 | 91.8 | −1.6 (1/8, p 0.06) | 85.17 |
  | elastic 60 + clean 20, oversampled | 77.7 | **−8.3 (0/8, p 0.008)** | **85.22** | 92.8 | −0.6 (3/8, p 0.42) | **86.18** |
  | wake 60, then 20 elastic dreams, oversampled | **86.0** | | 84.54 | **93.4** | | 85.09 |

- For **ankle boot, timing matters**: the same distortion and the same oversampling, spread through training and followed by clean epochs, leave ankle boot where the plain wake model is (77.7%), 8.3 points below the late dreams on all 8 seeds. Oversampling through training without distortion helps a little (+2.0 over wake), about as much as oversampled clean epochs at the end. For **trouser, it does not**: the during-training control comes within 0.6 points of the late dreams (not significant).
- The during-training control still gives the best overall accuracy for both classes (+1.1 over wake): it helps the common classes, the late dreams help the rare one.
- So the first result here that favours a dream phase over augmentation holds for the rare class with close relatives, not for the one without. That fits the "interpolating from related classes" reading better than the entry below concluded, but is one comparison per class and is not yet explained.
- A confound remains: the late-dream arm ends on distorted training, while the control ends on 20 clean epochs, which may undo the rare-class gain (the clean phase is where the model re-memorizes the 20 boots). Separating "late" from "ends distorted" needs, for example, the control without its clean phase (elastic + oversampling for 80 epochs) or the dream arm followed by clean epochs.

## 2026-12-10: Single-class scarcity (20 ankle boots or 20 trousers)
- Question (design from the 12-08 discussion): do dreams help more when one class has little data? Each seed's balanced split is cut to 20 images of one class, with 200 of every other class (`data.class_counts`; the other 1,800 training images and the val and test sets are the same as `baseline_fmnist`). Two rare classes: **ankle boot**, which has close relatives (sandal, sneaker), and **trouser**, which has none. If dreams help by interpolating from related classes, they should help ankle boot more.
- Arms, all at 80 epochs: 60 plain wake epochs (`configs/baseline_fmnist_rare_{boot,trouser}.yaml`), then 20 epochs of clean continuation, patch-recombination dreams (strength 0.35) or elastic-warp dreams (strength 0.2), each with natural sampling and with the rare class oversampled (repeated 10× so every class has 200 per epoch; `dream.oversample`; `configs/dream_fmnist_rare_*_{continue,recombine,elastic}.yaml`). Oversampled clean continuation is the key control: it shows the rare class as often as the dreams do, with no distortion. Also distorted first, then clean: elastic 0.2 or CutMix for 60 epochs, then 20 clean (`configs/baseline_fmnist_rare_*_{elastic,cutmix}_then_clean.yaml`). Strengths are the balanced-data picks, not retuned. 8 seeds; p is the exact sign-flip test. Final test confusion matrices are now saved in every `summary.json` (`test_confusion`, and `wake_test_confusion` for dream runs).
- Results: rare-class test accuracy (recall, %, mean over 8 seeds) and overall test accuracy (%). The changes are against oversampled clean continuation, with the number of seeds that improved:

  | arm | ankle boot | vs oversampled | overall | trouser | vs oversampled | overall |
  |---|---|---|---|---|---|---|
  | balanced data (200 of the class), wake | 94.2 | | 85.55 | 96.5 | | 85.55 |
  | wake 60 | 77.8 | −2.6 (0/8) | 84.10 | 90.3 | −0.9 (0/8) | 85.04 |
  | + 20 clean | 77.7 | −2.7 (0/8) | 84.11 | 90.4 | −0.9 (1/8) | 85.07 |
  | + 20 clean, oversampled | 80.4 | | 84.43 | 91.2 | | 85.17 |
  | + 20 recombination dreams | 76.8 | −3.6 (1/8) | 84.42 | 90.6 | −0.6 (3/8) | 85.29 |
  | + 20 recombination dreams, oversampled | 81.7 | +1.4 (6/8, p 0.35) | 84.69 | 93.2 | **+2.0 (7/8, p 0.047)** | 85.57 |
  | + 20 elastic dreams | 74.1 ± 11.0 | −6.3 (2/8) | 83.26 | 92.3 | +1.0 (6/8, p 0.11) | 84.98 |
  | + 20 elastic dreams, oversampled | **86.0** | **+5.6 (7/8, p 0.016)** | 84.54 | **93.4** | **+2.2 (6/8, p 0.031)** | 85.09 |
  | elastic 60, then 20 clean | 76.4 | −4.0 (0/8) | 85.16 | 91.6 | +0.3 (5/8) | 86.25 |
  | CutMix 60, then 20 clean | 76.2 | −4.2 (0/8) | 85.29 | 91.1 | −0.2 (3/8) | **86.47** |

- Cutting a class to 20 images costs it 16 points (ankle boot) or 6 points (trouser). The missing ankle boots are mostly called sneakers (4.5% → 17.7% of test boots), trousers mostly dresses.
- For the first time, a dream phase does something plain training does not: **elastic dreams with the rare class oversampled** raise ankle-boot accuracy by 8.1 points over the wake model (8/8 seeds) and 5.6 over oversampling alone (7/8, p 0.016); trouser by 3.1 and 2.2. Sneaker confusions fall from 17.7% to 10.6%. Rare-class precision drops slightly (98.4% → 97.3% for ankle boot), and overall accuracy rises 0.4 points.
- The dreams need the oversampling. Without it, elastic dreams hurt ankle boot on average (very unevenly across seeds: ± 11 points) and recombination dreams do nothing for it; the rare class is 1% of the dream batches.
- The schedule that is best overall does nothing for the rare class. Distorted first, then clean gives the highest overall accuracy (CutMix +1.2 to +1.4 over wake), but leaves ankle boot 1.4–1.6 points below the wake model and trouser about where oversampling puts it. Augmentation through training improves the common classes; a late phase that shows the rare class, varied, is what helps it.
- Interpolation from relatives is not supported. Ankle boot gains more in points, but it also had more to recover: elastic dreams with oversampling close about half of the gap to balanced data for both classes (8.1 of 16.4 points; 3.1 of 6.2). That looks like better generalization from few samples, not borrowing from sandals and sneakers.
- Caveats: these dreams distort stored images, so by the agreed definition they are dreams but not data-free; strengths were not retuned for this setting; 2 rare classes and several comparisons, so the trouser p-values (0.03–0.05) are weak. Rare-class accuracy rests on 1,000 test images per class.
- Next (team decision): check the effect at other counts (5, 50 images) and with retuned strengths; or test data-free dreams in this setting (VAE samples of the rare class), where a generator might finally add more than it costs.

## 2026-12-10: Alternating distorted and clean phases
- Question: distorted training followed by clean training is the best schedule so far (CutMix 60 + 20 clean, +1.33 over wake). Real sleep alternates with waking many times. Does alternating distorted and clean phases (several shorter cycles) do better than one switch? New option `train.cycles` in `run_baseline.py`: the 60 distorted and 20 clean epochs are split into equal cycles (for example 4 cycles = 15 distorted + 5 clean, four times), with the same optimizer throughout. Cycles must divide both 60 and 20, so the schedules are 1, 2, 4, 10 and 20 cycles (8 cycles, proposed first, does not divide them). Distortions: CutMix (alpha 1, prob 0.5; `configs/baseline_fmnist_cutmix_alternating.yaml`) and elastic warps at strength 0.2 (rho 0.5; `configs/baseline_fmnist_elastic_alternating.yaml`). 8 seeds, final epoch, compared seed by seed; p is the exact sign-flip test.
- Results (test accuracy %, mean ± SD over seeds; changes against 1 cycle, with the seeds that improved):

  | schedule | CutMix test | vs 1 cycle | CutMix ECE % | elastic test | vs 1 cycle | elastic ECE % |
  |---|---|---|---|---|---|---|
  | 1 cycle (60 + 20) | **86.96 ± 0.33** | | 8.3 | **86.51 ± 0.34** | | – |
  | 2 cycles (30 + 10) | 86.91 ± 0.34 | −0.05 (4/8, p 0.40) | 8.1 | 86.43 ± 0.39 | −0.08 (2/8, p 0.23) | 9.9 |
  | 4 cycles (15 + 5) | 86.92 ± 0.21 | −0.04 (4/8, p 0.62) | 7.7 | 86.49 ± 0.40 | −0.01 (2/8, p 0.89) | 9.6 |
  | 10 cycles (6 + 2) | 86.78 ± 0.35 | −0.19 (2/8, p 0.14) | 7.0 | 86.13 ± 0.40 | −0.37 (2/8, p 0.047) | 9.5 |
  | 20 cycles (3 + 1) | 86.54 ± 0.37 | −0.43 (0/8, p 0.008) | 6.5 | 85.97 ± 0.36 | −0.54 (2/8, p 0.031) | 9.2 |

  Against the plain wake model (85.55%), every schedule still helps on 8/8 seeds (7/8 for elastic at 20 cycles). Against CutMix for 80 epochs with no clean phase (86.08%), all CutMix schedules win (6–8/8 seeds); elastic at 10–20 cycles no longer does.
- Alternating does not help. Up to 4 cycles it makes no difference; with more, shorter cycles accuracy falls, and at 20 cycles significantly for both distortions. The one steady trend is calibration and test loss: more cycles lower both (CutMix ECE 8.3% → 6.5%, test loss 0.56 → 0.47), but for accuracy a single long clean phase at the end is best. What seems to matter is ending on enough clean training, not repeating the switch.
- Reproducibility note: results depend on the number of CPU threads. These runs used `OMP_NUM_THREADS=3`, which reproduced the earlier elastic 60 + 20 run exactly (86.61% on seed 0, 86.04% before the clean epochs); the default thread count gave 86.47%. The 1-cycle CutMix row is a new run with the same optimizer throughout, so it differs from the earlier fresh-Adam CutMix 60 + 20 (86.89%). The 1-cycle elastic row is the earlier run (`baseline_fmnist_elastic_then_clean`, strength 0.2), recorded before ECE was logged.

## 2026-12-10: Results write-up
- The dream-phase results so far are written up in a Claude Doc: [Dreaming as synthetic replay: results](https://claude.ai/artifact/NyNu3c7iBJinknMfM9DcVS). It covers the setup, dreams built from training images, the order comparison (distorted, then clean training), the data-free dreams, what they mean for the Overfitted Brain Hypothesis, and limitations. Its three citations (Hoel 2021, Crick and Mitchison 1983, Golatkar et al. 2019) were checked against the sources.

## 2026-12-09: Data-free dreams from a VAE trained in the wake phase
- Question: inverted dreams looked nothing like clothes (entry below). Do dreams from a generator that has learned what the data looks like work better? A conditional VAE (`src/dreamreplay/vae.py`; latent 16, two conv layers each way) is trained on each seed's 2,000 training images (`experiments/train_vae.py`, `configs/vae_fmnist.yaml`). It trains for 75 epochs, where validation loss was lowest on seed 0, and overfits after that. The dream phase still loads no training image: each batch is VAE samples for random classes, with latent temperature T (z ~ N(0, T²)) as the dream strength. T 0.5 gives typical items, T 2 strange ones (`docs/figures/vae_dreams.png`, seed 0, one row per class). Two labels: `class`, the class the VAE was asked to draw (generative replay), and `teacher`, the frozen wake model's soft predictions (self-distillation). No anchor; `rho` 0; 20 epochs of 32 steps; fresh Adam.
- The samples are recognisable but not reliable: the wake models agree with the VAE's class on 78% of samples at T 0.5, 57% at T 1 and 33% at T 2 (mean of seeds 0–2), while staying about 89% confident.
- Pilot (seed 0, 6 epochs): class labels lose 2–12 points at both learning rates tried; teacher labels do nothing at 1e-4 and lose 0.3–0.7 points at 1e-3. The 3-seed runs use 1e-4 for class labels (`configs/dream_fmnist_vae_class.yaml`) and 1e-3 for teacher labels (`configs/dream_fmnist_vae_teacher.yaml`).
- Results, 3 seeds (0–2), final epoch, changes against each seed's wake model (85.27%, test loss 0.99, ECE 11.4%):

  | dreams (temperature) | val acc % | test acc change (per seed) | test loss change | ECE change (points) |
  |---|---|---|---|---|
  | VAE, class labels (0.5) | 76.00 | −9.55 (−10.4, −8.9, −9.4) | +0.86 | +7.8 |
  | VAE, class labels (1) | 77.17 | −8.41 (−7.5, −7.9, −9.8) | +0.04 | +2.6 |
  | VAE, class labels (2) | 78.79 | −6.23 (−5.3, −5.9, −7.6) | −0.35 | −8.6 |
  | VAE, teacher labels (0.5) | 85.46 | −0.67 (−0.6, −0.7, −0.7) | −0.05 | +0.1 |
  | VAE, teacher labels (1) | 85.75 | −0.37 (−0.3, −0.6, −0.2) | −0.08 | −0.1 |
  | VAE, teacher labels (2) | 85.67 | −0.62 (−0.6, −0.6, −0.7) | −0.13 | −0.3 |

- No VAE dream improves the wake model, at any temperature, on any seed. Picking the dream epoch by validation accuracy does not change this: the best seed gains +0.03 (teacher labels, T 0.5); class labels are still 2–7 points down.
- Class labels replace the classifier's knowledge with the VAE's blurrier and often wrong version of each class. Only at T 2 do they buy something: calibration error falls from 11.4% to 2.8% (and test loss by 0.35), for 6 points of accuracy.
- Teacher labels keep the model close to where it was, losing 0.4–0.7 points. Self-distillation on the model's own predictions cannot add knowledge; at best it smooths the model, and here even that costs a little.
- What it means, with the inversion entry below: in this setup no data-free dream we have tried helps. Dreams from the model alone are fooling images; dreams from a generator are worse data than the data. The one consistent effect is lower test loss, always paid for in accuracy, except for teacher-labelled VAE dreams, which lower loss and cost about half a point. A dream only helped when it was built from real images and mixed with them (recombination), and the best schedule overall uses real distorted images before clean training.
- Next (team decision): write up the dream results as a negative result alongside the distorted-then-clean schedule; or, if continuing, test whether dreams help when data is scarce for one class (the ankle-boot design discussed on 12-08), where a generator might add more than it costs.

## 2026-12-09: Data-free dreams (model inversion, unlearning)
- Definition agreed for the report: dreaming = training on synthetic inputs in an offline phase after wake training. Every dream so far distorted stored training images and kept half of each batch clean, so it could not be told apart from data augmentation. These dreams use no training data at all: no training image is loaded in the dream phase (`rho` is 0), and each batch is made from the model alone (`src/dreamreplay/data_free.py`, run with `run_dream.py` when `dream.source` is set).
- How dreams are made: start from random pixels and adjust them for 50 steps until the current model assigns each to a random class (model inversion), with a total-variation penalty `tv` for smoothness. The control is the same random pixels without inversion (`source: noise`). Two targets: `class` (reinforce, as in generative replay) and `uniform` (unlearn: make the model less confident on its own dreams, after Crick and Mitchison's 1983 "reverse learning" theory of REM sleep; to be checked before citing). A weight anchor, `anchor × ||w − w_wake||²`, keeps the model near the wake model without data. Dream learning rate 1e-4 (10× below wake; at 1e-3 unlearning collapses to chance within one epoch), fresh Adam, 20 epochs of 32 steps (one wake epoch's worth). Calibration is now recorded for every evaluation (`*_ece`, expected calibration error, 15 bins).
- What the dreams look like (`docs/figures/inverted_dreams.png`, `experiments/show_inverted_dreams.py`): nothing like clothes. With `tv` 0.1 they are high-contrast noise, and with `tv` 10 smooth gray blobs, yet the wake model gives its target class 99–100% confidence. It calls a flat gray square "Bag" at both settings. The model's own dreams show how overconfident it is off the data. (The model has no batch normalization, so the usual trick for natural-looking inversions is not available.)
- Results, 3 seeds (0–2), final epoch, changes against each seed's wake model (85.27% test accuracy, test loss 0.99, ECE 11.4%):

  | dreams (anchor) | val acc % | test acc change | test loss change | ECE change (points) |
  |---|---|---|---|---|
  | inverted, unlearn (10) | 76.99 | −8.74 | −0.23 | −5.1 |
  | inverted, unlearn (30) | 83.39 | −2.65 | −0.13 | −0.2 |
  | inverted, unlearn (100) | 85.81 | −0.33 | −0.08 | −0.2 |
  | inverted, unlearn (300) | 86.30 | +0.01 | −0.04 | −0.2 |
  | smooth inverted (tv 10), unlearn (30) | 84.83 | −1.22 | −0.17 | −0.3 |
  | smooth inverted (tv 10), unlearn (100) | 85.95 | −0.26 | −0.08 | −0.2 |
  | smooth inverted (tv 10), unlearn (300) | 86.28 | −0.05 | −0.03 | −0.1 |
  | noise, unlearn (10) | 77.27 | −9.06 | +0.67 | +7.2 |
  | noise, unlearn (100) | 81.63 | −4.63 | +0.41 | +3.8 |
  | noise, unlearn (300) | 84.49 | −1.52 | +0.13 | +1.1 |
  | inverted, reinforce (0) | 72.88 | −13.15 | +2.80 | +13.4 |
  | inverted, reinforce (10) | 86.33 | +0.01 | 0.00 | 0.0 |

- No data-free dream improves the wake model. Validation picks the strongest anchor for each variant, where the model barely changes (within ±0.05 points of test accuracy).
- Unlearning on inverted dreams trades accuracy for test loss: the weaker the anchor, the lower the test loss and the lower the accuracy, on every seed. Calibration hardly moves unless accuracy collapses. The lower loss most likely comes from less confident wrong answers, as with temperature scaling, but that is not checked.
- Inversion matters: unlearning on plain noise is worse at every anchor and makes loss and calibration worse too, while unlearning on the model's own dreams lowers test loss. So the dreams do target something the model uses on real images; removing it just costs accuracy as well.
- Reinforce does nothing with an anchor (inverted dreams are already near-certain, so the loss is about 0) and is destructive without one (−13 points, one seed −29).
- Seed-0 pilot (3 epochs, learning rates 1e-3 to 1e-5, anchors 0 to 100) agreed: every setting either collapsed, stayed put, or traded accuracy for loss.
- What it means: with this model, dreaming without data does not consolidate anything useful. The wake model's dreams are fooling images, not memories, so there is little to replay and unlearning them removes useful features along with spurious ones. A model with a better picture of the data (a generator trained in the wake phase, or a model with batch normalization so inversions look natural) might dream more usefully.
- Next (team decision): try a small generator (VAE) trained in the wake phase as the dream source, or stop here and write up the negative result alongside the distorted-then-clean schedule.

## 2026-12-08: Transformation dreams (blur, elastic) in both orders
- Question: do transformation dreams help, and does the order matter? Two new strategies in `src/dreamreplay/dream.py`: `gaussian_blur` (Gaussian blur, sigma = strength × 8 px) and `elastic` (a random displacement field smoothed with sigma 3 px, scaled to strength × 8 px RMS). Unlike noise, a transformation never removes all class information, so strength 1 is calibrated by difficulty: the 8 wake models score about 28% on transformed test images at strength 1 for both. Wake-model test accuracy (%) on transformed test images:

  | strength | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | noise (for reference) | 85.3 | 83.1 | 78.7 | 64.6 | 46.9 | 19.9 | 10.0 |
  | blur | 85.3 | 82.0 | 69.2 | 55.3 | 45.4 | 32.8 | 27.8 |
  | elastic | 85.3 | 82.3 | 77.5 | 66.6 | 54.7 | 38.5 | 28.1 |

- Order A (proposal): 60 wake epochs, then 20 dream epochs (`configs/dream_fmnist_blur.yaml`, `configs/dream_fmnist_elastic.yaml`; fresh Adam, rho 0.5, original labels). Order B (reverse): 60 epochs with the same transformation applied to half of each batch, then 20 clean epochs with the same optimizer (`configs/baseline_fmnist_blur_then_clean.yaml`, `configs/baseline_fmnist_elastic_then_clean.yaml`; `augment: {name: dream, ...}` and the new `train.clean_epochs`). Same 8 seeds and wake checkpoints as the CutMix entry below, so all 80-epoch rows compare seed by seed. Strengths are picked by mean validation accuracy; p is the exact sign-flip test over 8 seeds. Changes are against the plain 60-epoch wake model (85.55%).

  | strength | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|
  | blur, A: wake → dream | −1.14 | −0.96 | −1.29 | −1.39 | −1.22 | −1.52 |
  | blur, B: 60 epochs only | −0.42 | −1.39 | −1.27 | −1.15 | −0.98 | −1.01 |
  | blur, B: then 20 clean | −0.25 | −0.41 | −0.42 | −0.36 | −0.42 | −0.28 |
  | elastic, A: wake → dream | −0.50 | −0.21 | −0.45 | −0.65 | −1.25 | −1.31 |
  | elastic, B: 60 epochs only | −0.20 | +0.04 | −0.16 | −0.67 | −1.11 | −1.06 |
  | elastic, B: then 20 clean | +0.81 | **+0.96** | +0.82 | +0.41 | +0.14 | −0.02 |

  | run (80 epochs, validation-picked strength) | test acc % | test loss | vs plain wake | vs CutMix 80 |
  |---|---|---|---|---|
  | blur dreams (0.2) | 84.59 ± 0.62 | 1.27 | −0.96 (0/8) | −1.49 (0/8, p 0.008) |
  | blur 60 → 20 clean (0.1) | 85.30 ± 0.49 | 1.28 | −0.25 (1/8) | −0.78 (1/8, p 0.02) |
  | elastic dreams (0.1) | 85.05 ± 0.41 | 0.75 | −0.50 (0/8) | −1.03 (0/8, p 0.008) |
  | **elastic 60 → 20 clean (0.2)** | **86.51 ± 0.36** | 0.82 | **+0.96 (8/8, p 0.008)** | +0.42 (6/8, p 0.09) |
  | CutMix 60 → 20 clean, restored Adam | 86.85 ± 0.32 | 0.57 | +1.29 | +0.76 |

- No transformation dream helps. Blur dreams lower test accuracy at every strength on every seed, by about 1 point even at the mildest strength; blurred images seem to teach the model features that do not transfer to sharp ones. Elastic dreams cost less (−0.21 at best) but never beat the wake model. This matches noise dreams with original labels, and unlike recombination dreams, these keep the original label, so they add no label mixing.
- The order matters a lot. For both transformations, the reverse order (transformed training, then clean) beats the proposal order on all 8 seeds: +0.71 for blur and +1.46 for elastic at each order's validation pick (p 0.008 for both). The clean epochs themselves add +0.17 (blur) and +0.91 (elastic) over the transformed model they start from, all 8 seeds.
- Elastic, then clean, reaches 86.51%, the second-best result so far, ahead of CutMix for 80 epochs (+0.42, 6/8 seeds, p 0.09) but behind CutMix, then clean (−0.34, 1/8 seeds better, p 0.10). Blur, then clean, still ends below the plain wake model.
- What it means: this repeats the CutMix result with a different kind of distortion. A distortion that keeps the label and stays realistic (elastic) helps when it comes first and clean training follows; the same distortion used as a dream after training hurts. A distortion that changes the image statistics (blur) hurts in either order. So for the report, the useful finding is the schedule (distorted phase, then a clean consolidation phase), not dreaming after overfitting.
- Next (team decision): whether to make the distorted-then-clean schedule the main method, and whether to try CutMix plus elastic in the first phase, alternating phases, and CIFAR-10.

## 2026-12-08: CutMix at the same training budget (80 epochs)
- Question: at the same 80 epochs, do dreams beat CutMix, and do they add anything on top of it? Same 8 seeds and same computer as the late-CutMix entry below. New runs: CutMix (alpha 1.0, half the batches) for 60 epochs (`configs/baseline_fmnist_cutmix_wake.yaml`) and for 80 epochs (`configs/baseline_fmnist_cutmix_80.yaml`); recombination dreams on the 60-epoch CutMix models, all 7 strengths (`configs/dream_fmnist_cutmix_wake_recombine.yaml`); and 20 clean epochs on the CutMix models with the restored Adam state (`configs/dream_fmnist_cutmix_wake_clean_restore.yaml`). The 60-epoch CutMix runs match epoch 60 of the 80-epoch runs exactly. Dream strengths are picked by mean validation accuracy. p is the exact sign-flip test over 8 seeds.

  | run (80 epochs unless noted) | test acc % | test loss | vs plain wake (60) | vs CutMix 80 |
  |---|---|---|---|---|
  | plain, 60 epochs (wake model) | 85.55 ± 0.41 | 0.96 | | −0.53 |
  | plain 60 + 20 clean | 85.60 ± 0.41 | 1.02 | +0.05 | −0.49 |
  | plain 60 + late CutMix dreams (0.2) | 85.84 ± 0.26 | 0.43 | +0.29 | −0.25 |
  | plain 60 + recombination dreams (0.35) | 85.91 ± 0.47 | 0.45 | +0.36 | −0.17 (2/8 better, p 0.27) |
  | CutMix, 60 epochs | 85.88 ± 0.36 | 0.43 | +0.33 | −0.20 |
  | CutMix, 80 epochs | 86.08 ± 0.52 | 0.43 | +0.53 | |
  | CutMix 60 + recombination dreams (0.35) | 86.34 ± 0.53 | 0.44 | +0.79 | +0.26 |
  | **CutMix 60 + 20 clean**, fresh Adam | **86.89 ± 0.27** | 0.70 | **+1.33 (8/8, p 0.008)** | **+0.80 (8/8, p 0.008)** |
  | **CutMix 60 + 20 clean**, restored Adam | **86.85 ± 0.32** | 0.57 | +1.29 | +0.76 (8/8, p 0.008) |

- At the same budget, no dream beats CutMix. Recombination dreams after plain training (85.91) end below CutMix for 80 epochs (86.08) and beat it on only 2 of 8 seeds, though the gap is not significant (p = 0.27).
- The best result by far is the opposite order: CutMix first, then clean training. 20 clean epochs after 60 CutMix epochs reach 86.9%, +1.0 over the CutMix model they start from and +0.8 over continuing CutMix, on all 8 seeds. The fresh optimizer is not the cause: with the restored Adam state the result is the same (86.85, a difference of −0.04, p = 0.5). Most of the gain comes in the first 5 clean epochs (85.9% → 86.7%), while test loss rises again (0.43 → 0.70 with fresh Adam), so the model gets more accurate but more overconfident.
- Recombination dreams on top of CutMix help a little (+0.46 at the validation pick, 6/8 seeds, p = 0.08) but much less than clean epochs, and validation picks strength 0 (clean) over every dream strength (87.45% vs at most 86.90%).
- What it means: in this setup, the useful schedule is "train on mixed or distorted data, then consolidate on clean data", the reverse of the wake-then-dream order in the proposal. It fits Golatkar et al. (2019), who found that data augmentation matters mostly early in training (to be checked before citing), and the common practice of turning strong augmentation off for the last epochs. One reading for the report: the Overfitted Brain Hypothesis treats dreams as a correction after overfitting, but here distorted data works better before clean training than after it.
- Next (team decision): whether to reframe the dream phase around this schedule (distorted phase, then clean phase; or alternating wake and dream phases), and whether to check it on CIFAR-10. Also check calibration, since the clean phase brings back overconfidence.

## 2026-12-08: Late CutMix vs recombination dreams
- Question: do recombination dreams do more than CutMix applied after overfitting? New strategy `cutmix_box` (`configs/dream_fmnist_cutmix_box.yaml`): each dreamed image gets one square box from one other training image, covering a fraction `strength` of the area, labels mixed by area. This is standard CutMix with a fixed box size, run only in the dream phase. It matches `patch_recombine`'s expected pasted area, but in one box from one donor instead of grid patches from many. At strength 1 the box is the whole image, so a dream is just another clean training image.
- Both sweeps ran with 8 seeds from the same wake checkpoints on one computer (Dylan's: seeds 0–2 are the committed October runs, seeds 3–7 retrained; 85.55% mean wake test accuracy). Patch recombination was rerun from those checkpoints (`configs/dream_fmnist_recombine_rerun.yaml`) so the comparison is seed by seed. Strength 0 (clean continuation) is shared. Changes are against each seed's wake model; p is the exact sign-flip test over 8 seeds, as in the 12-07 entry. The wake files committed under `results/baseline_fmnist/seed3`–`seed7` are still Colin's; the wake rows of these runs are in each dream `history.csv`.

  | strength | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | val acc %, patch recombination | 86.28 | 86.49 | 86.52 | **86.67** | 86.46 | 86.31 | 86.41 |
  | test acc change, patch recombination | +0.05 | +0.21 | +0.24 | **+0.36** | +0.18 | +0.04 | +0.08 |
  | seeds better / p, patch recombination | 4/8, 0.36 | 6/8, 0.14 | 7/8, 0.06 | **6/8, 0.03** | 5/8, 0.22 | 6/8, 0.85 | 5/8, 0.31 |
  | val acc %, late CutMix | 86.28 | 86.29 | **86.41** | 86.27 | 86.34 | 85.99 | 85.99 |
  | test acc change, late CutMix | +0.05 | +0.11 | **+0.29** | +0.14 | +0.08 | −0.13 | −0.30 |
  | seeds better / p, late CutMix | 4/8, 0.36 | 4/8, 0.48 | **7/8, 0.06** | 6/8, 0.48 | 5/8, 0.64 | 4/8, 0.63 | 3/8, 0.23 |
  | test loss, patch recombination | 1.02 | 0.47 | 0.46 | 0.45 | 0.46 | 0.49 | 0.51 |
  | test loss, late CutMix | 1.02 | 0.46 | 0.43 | 0.42 | 0.42 | 0.45 | 0.96 |

- The recombination result replicates on a second computer: validation again picks strength 0.35, and test accuracy rises 0.36 points (Colin: +0.26), better on 6 of 8 seeds, p = 0.03.
- Late CutMix does about as well. Validation picks strength 0.2, at +0.29 points (7 of 8 seeds, p = 0.06). At each method's validation-picked strength, patch recombination beats late CutMix by only 0.08 points (per seed: −0.54 to +0.68; p = 0.63). So the evidence does not show that recombining many donors in a grid adds anything over CutMix applied after overfitting.
- The shapes differ: late CutMix falls below the wake model at large boxes (−0.30 at strength 1, which is clean replay of other images and leaves test loss at 0.96, like the control), while patch recombination stays at or above it at every strength. Patch recombination is better at strength 0.35 (+0.23, p = 0.02), but that is one of six post hoc comparisons and not where CutMix peaks.
- What it means: the gain comes from mixing labels by area after overfitting, which ordinary CutMix also does. In this form, "dreaming" behaves like late CutMix rather than something new. The open question is whether timing matters: CutMix from the start of training (+0.55, 3 seeds, 60 epochs) still looks better than either dream.
- Next: CutMix for 80 epochs from the start and CutMix wake followed by dreams, on these same 8 checkpoints, to compare at the same training budget. Share one set of wake checkpoints so everyone's runs start from the same models.

## 2026-12-07: Recombination dreams
- New dream strategy `patch_recombine` (`configs/dream_fmnist_recombine.yaml`): each image is cut into a 4 × 4 grid of 7 × 7 patches, and each patch is replaced, with probability equal to the strength, by the same patch of a randomly chosen other training image. At strength 1 an image is a collage of up to 16 other images. Each class in the label is weighted by the share of the area it supplied, as in CutMix. Control: `patch_recombine_keep_label` (`configs/dream_fmnist_recombine_keep_label.yaml`) uses the same images, but each keeps its own original label, as the noise dreams do.
- Same protocol as the fresh-optimizer noise sweep: 20 dream epochs, rho 0.5, fresh Adam, 7 strengths. Labels by area were run with 8 seeds (0–7); original labels and the noise rerun with 3 (0–2). The wake models were all trained on one computer (85.7% ± 0.4% test accuracy over 8 seeds; 85.4% for seeds 0–2, the same as the earlier rerun on this computer), and the noise sweep was rerun from the same checkpoints, so all dream types start from the same wake models. Changes are per seed, against that seed's wake model. p is an exact two-sided sign-flip test over the 8 seeds (all 256 sign patterns).

  | strength | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | val acc %, labels by area (8 seeds) | 86.3 | 86.5 | 86.5 | **86.6** | 86.4 | 86.4 | 86.3 |
  | test acc change, labels by area (8 seeds) | −0.03 | +0.11 | +0.13 | **+0.26** | +0.06 | +0.01 | −0.09 |
  | seeds better, labels by area | 3/8 | 4/8 | 6/8 | **7/8** | 5/8 | 3/8 | 4/8 |
  | p, labels by area | 0.61 | 0.39 | 0.25 | **0.04** | 0.68 | 0.95 | 0.76 |
  | test acc change, original labels (3 seeds) | −0.00 | −0.50 | −0.41 | −0.41 | −0.25 | −0.24 | −0.12 |
  | test acc change, noise rerun (3 seeds) | −0.00 | −1.72 | −1.25 | −1.01 | −1.07 | −0.96 | −0.72 |
  | test loss, labels by area (8 seeds) | 1.03 | 0.47 | 0.46 | 0.45 | 0.46 | 0.49 | 0.51 |
  | test loss, original labels (3 seeds) | 1.07 | 0.60 | 0.55 | 0.51 | 0.47 | 0.48 | 0.53 |

- Recombination dreams with labels by area are the first dreams that do not lower accuracy. Validation accuracy picks strength 0.35 (the same pick with 3 or 8 seeds), where test accuracy rises from 85.65% to 85.90%, **+0.26 points, better on 7 of 8 seeds, p = 0.04**. Against the strength-0 control (20 more clean epochs) it is +0.28, p = 0.03. Accuracy rises up to 0.35 and falls back to the wake level at 1.0, in validation and test accuracy alike: a weak inverted U, the shape the hypothesis predicts.
- How strong that is: the effect is small (about 26 more correct test images out of 10,000), and one seed carries much of it (seed 6: +0.96; without it the mean is +0.16, median +0.09). Seeds 0–2 gave +0.32 and the new seeds 3–7 gave +0.22, so the first estimate was a little high but the direction held. The other strengths are not distinguishable from zero.
- The labels matter more than the images: the same recombined images with their original labels lower accuracy at every strength (−0.1 to −0.5 points on seeds 0–2, where labels by area gave −0.05 to +0.32), though by less than noise dreams (−0.7 to −1.7). Labeling a collage with one class teaches the model something false, like teacher labels on noise.
- Test loss falls from 0.95 to 0.45 with labels by area, below every noise strength (0.66 at best), and it drops almost fully at strength 0.1.
- Compared with the baselines: CutMix during wake training gave +0.55 points (3 seeds). Recombination dreams after overfitting recover +0.26, so they do not beat CutMix applied from the start.
- The noise rerun lands below Dylan's numbers (for example −1.72 vs −0.8 at strength 0.1), because hardware moves results by a few tenths of a point. The conclusion is the same: noise lowers accuracy at every strength.
- `num_classes` was added to the strategy signature, since labels by area need it. Noise dreams give bit-identical batches to before.
- Wake results for the new seeds 3–7 are in `results/baseline_fmnist/seed3`–`seed7`. Seeds 0–2 there are still the committed runs from another computer, so rerun the wake baseline before reproducing the dreams.
- Next: a "CutMix wake plus recombination dreams" run, to see if dreams add anything on top of CutMix, and the same 8 seeds for the original-label control.

## 2026-12-01: Teacher labels for noise dreams
- Same noise sweep with a fresh optimizer, but each dreamed image is labeled with the frozen wake model's softmax prediction on that dreamed image (`labels: teacher`, `configs/dream_fmnist_noise_teacher.yaml`). Strength 0 is self-distillation on clean images.

  | strength | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | test acc %, original labels | 85.3 ± 0.5 | 84.5 ± 0.3 | 84.4 ± 0.4 | 84.5 ± 0.4 | 84.4 ± 0.7 | 84.4 ± 0.5 | 84.8 ± 0.7 |
  | test acc %, teacher labels | 85.4 ± 0.5 | 84.3 ± 0.7 | 84.3 ± 0.6 | 84.2 ± 0.6 | 84.6 ± 0.3 | 84.3 ± 0.7 | 83.7 ± 1.4 |
  | test acc % after first dream epoch, teacher | 84.2 | 84.8 | 84.2 | 84.4 | 84.4 | 84.0 | 83.1 |
  | test loss, original labels | 1.05 | 0.85 | 0.80 | 0.73 | 0.69 | 0.66 | 0.65 |
  | test loss, teacher labels | 0.99 | 0.76 | 0.74 | 0.73 | 0.75 | 0.76 | 0.83 |

- Teacher labels do not help either: at every strength above 0, test accuracy ends 0.4 to 2.6 points below the wake model on every seed. The difference from original labels is within seed noise, except at strength 1, where teacher labels are about 1 point worse (seed 2 drops 2.6 points).
- Why: the wake model is confidently wrong on noisy images. On its own training images, its top prediction matches the true label for 88% of images at strength 0.2, 50% at 0.5, 10% at 1.0 (chance), while its mean top probability stays at 0.93 to 1.00. On pure noise it puts 97–100% of images into a single class with about 99% confidence. So teacher labels at high strength teach "noise means class k", and test loss rises again instead of falling.
- Teacher labels lower test loss at low strengths (0.76 vs 0.85 at strength 0.1) but give no accuracy gain, and the U shape in test loss (lowest near strength 0.35) comes from the teacher's labels getting worse, not from a useful distortion level.
- Next: transformation and recombination dreams, which keep class content. For teacher labels to be useful, the teacher probably needs calibration (for example, a temperature) so it is not near-certain on noise.

## 2026-12-01: Fresh vs restored optimizer for the dream phase
- Same noise sweep (7 strengths × 3 seeds), but the dream phase starts a fresh Adam optimizer (same settings, new state) instead of restoring the wake phase's state (`dream.optimizer: fresh`, `configs/dream_fmnist_noise_fresh_opt.yaml`).

  | strength | 0 | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | test acc %, restored | 85.2 ± 0.4 | 84.0 ± 0.3 | 84.2 ± 0.5 | 84.2 ± 0.4 | 84.1 ± 0.4 | 83.5 ± 0.5 | 83.0 ± 0.2 |
  | test acc %, fresh | 85.3 ± 0.4 | 84.5 ± 0.2 | 84.4 ± 0.4 | 84.5 ± 0.3 | 84.4 ± 0.6 | 84.4 ± 0.4 | 84.8 ± 0.5 |
  | test acc % after first dream epoch, restored | 85.3 | 82.3 | 82.0 | 81.0 | 79.3 | 73.7 | 70.0 |
  | test acc % after first dream epoch, fresh | 84.6 | 84.1 | 83.7 | 83.7 | 83.2 | 83.1 | 81.4 |
  | test loss, fresh | 1.05 | 0.85 | 0.80 | 0.73 | 0.69 | 0.66 | 0.65 |

- The restored Adam state causes most of the first-epoch accuracy drop, and the drop grows with strength: at strength 1 accuracy falls to 70.0% with the restored state but only to 81.4% with a fresh one. A fresh optimizer ends higher at every strength, by 0.1 to 1.8 points (largest at strength 0.75 and 1).
- With either optimizer, noise dreams still do not beat the wake model: at every strength above 0, test accuracy ends 0.0 to 1.4 points lower on every seed. Test loss still falls (0.99 → 0.65), a little less than with the restored state at high strength.
- Decision: the dream phase now uses a fresh optimizer by default (`dream.optimizer: fresh`), so results reflect the dream data and not a leftover optimizer state. This replaces the protocol document's recommendation to keep the wake phase's optimizer state. The earlier noise results with the restored state stay in `results/dream_fmnist_noise/` for comparison, and that config sets `optimizer: restore` explicitly.

## 2026-12-01: First dream phase (Gaussian-noise dreams)
- Shared dream code: `src/dreamreplay/dream.py` (strategies take a strength from 0 = unchanged to 1 = no class information; a fraction `rho` of each batch stays clean; labels are the original ones or the frozen wake model's soft predictions) and `experiments/run_dream.py`, which continues from the wake checkpoints with the same Adam optimizer state.
- Protocol as agreed: 20 dream epochs after the 60 wake epochs, rho = 0.5, original labels, 3 seeds. Noise is a variance-preserving blend, sqrt(1 - s) x + sqrt(s) noise. Strength 0 is the clean-continuation control.
- Results (final test accuracy, wake phase 85.3% ± 0.5%, test loss 0.99):

  | strength | 0 (control) | 0.1 | 0.2 | 0.35 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|---|---|
  | test acc % | 85.2 ± 0.4 | 84.0 ± 0.3 | 84.2 ± 0.5 | 84.2 ± 0.4 | 84.1 ± 0.4 | 83.5 ± 0.5 | 83.0 ± 0.2 |
  | test loss | 1.06 | 0.96 | 0.83 | 0.78 | 0.68 | 0.57 | 0.57 |

- Noise dreams do not improve accuracy: every strength above 0 lowers it, by 1.1 to 2.3 points, and on every seed. No inverted U for accuracy. They do lower test loss steadily, like the regularizers did. The control shows that 20 more clean epochs change nothing.
- Accuracy drops sharply in the first dream epoch (to 70–82%) and only partly recovers by epoch 80. One likely cause: the restored Adam state was built while training loss was near zero, so new gradients produce very large steps. A one-seed check with a fresh Adam optimizer softens the drop (strength 0.1: 84.9% after the first dream epoch instead of 82.5%) but still ends below the wake model. So it explains part of the drop, not all of it.
- The early-stopping column of `summarize.py` is 85.2% for every dream run because the best validation epoch always falls in the wake phase.
- Next: decide whether the dream phase should reset the optimizer or use a lower learning rate; try teacher labels; try transformation and recombination dreams, which change content rather than adding pixel noise.

## 2026-11-28: Augmentation, label smoothing, mixup, CutMix, early stopping
- Same setup as the wake-phase baseline, 3 strengths × 3 seeds each, strength picked by mean validation accuracy: standard augmentation (random shifts of 0, 2 or 4 pixels plus horizontal flips), label smoothing (0.05, 0.1, 0.2), mixup (alpha 0.1, 0.4, 1.0) and CutMix (alpha 0.5, 1.0, 2.0, on half the batches). Early stopping is read from the existing logs: test accuracy at the epoch with the best validation accuracy.
- Compared seed by seed with the plain baseline rerun on the same computer (85.4% test accuracy), since hardware alone moves results by about 0.2 points:
  - CutMix (alpha 1.0): 86.0% ± 0.1%, +0.55 points, better on 3/3 seeds.
  - Label smoothing (0.05): 85.9% ± 0.1%, +0.50 points, better on 2/3 seeds and tied on the third.
  - Shifts of up to 2 pixels plus flips: 85.8% ± 0.4%, +0.41 points, better on 3/3 seeds. Test accuracy was still rising at epoch 60, so longer training may help.
  - Mixup (alpha 0.4): 85.4% ± 0.3%, no gain.
  - Early stopping: no gain for the plain baseline (85.2%).
- All four techniques halve test loss (0.99 → 0.44 to 0.54), so they fix overconfidence like dropout did. Unlike dropout and weight decay, three of them also add a small accuracy gain. These are the techniques that give the model new training inputs or softer targets rather than limiting its capacity.
- The gains are about half a point, close to the seed-to-seed spread. More seeds (5 or more) would make them conclusive.
- What this means for the dream phase: CutMix and mixup are close to the planned "recombination" dreams, so the dream phase should be compared against them. Data augmentation and CutMix use the new `batch_fn` hook in `fit`, which dream strategies can use too.
- References used: Zhang et al. (2018) for mixup and Yun et al. (2019) for CutMix, both already listed. New: Szegedy et al. (2016) for label smoothing.

## 2026-11-08: Regularization baselines (dropout, weight decay)
- Same setup as the wake-phase baseline plus one regularizer at a time, 3 seeds per setting: dropout in the MLP head (0.25, 0.5, 0.75) and decoupled weight decay with AdamW (0.03, 0.1, 0.3, 1, 10). The strength to report is chosen by mean validation accuracy, not test accuracy.
- Neither improves test accuracy. Best dropout (0.25): 85.3% ± 0.2%. Best weight decay (0.1): 85.2% ± 0.3%. No regularization: 85.3% ± 0.5%. All dropout rates and weight decay up to 0.3 are within noise of each other. Stronger weight decay hurts (83.4% at 1, 76.1% at 10).
- They do fix overconfidence. Final test loss falls from 0.99 to 0.43 with dropout 0.75 and to 0.61 with weight decay 1. With dropout 0.75, test loss reaches its minimum only at epoch 56, versus epoch 7 without regularization.
- The generalization gap misleads on its own. Weight decay 10 has the smallest gap (2.9 points) only because it cannot fit the training set, and it has the worst test accuracy.
- What this means for the dream phase: in this setup, overfitting shows up as overconfidence rather than lost accuracy, and limiting capacity does not recover accuracy. If dreaming raises test accuracy, it is doing something dropout and weight decay cannot. Standard data augmentation, which also adds new training inputs, is the key baseline still to run.
- New reference: Loshchilov & Hutter (2019) on decoupled weight decay (AdamW).

## 2026-10-30: Wake-phase baseline
- Small CNN (2 conv layers, width 32, no dropout or weight decay) trained with Adam (lr 1e-3) for 60 epochs on a class-balanced 2,000-image Fashion-MNIST subset.
- Results over 3 seeds: train accuracy 100%, test accuracy 85.3% ± 0.5%, generalization gap 14.7% ± 0.5%. Train accuracy reaches 100% by about epoch 30. From epoch 10 to 60, test loss roughly doubles (about 0.48 to 1.0) while test accuracy stays flat, so the model clearly overfits.
- Checkpoints (`results/baseline_fmnist/seed*/wake.pt`, not committed) will be the starting point for the dream phase.

## 2026-10-30
- Repository initialized. Proposal and professor feedback added to `docs/`.
- Feedback to address:
  - Survey standard data augmentation for vision, and consider new augmentations inspired by the visual cortex during sleep.
  - Compare against regularizers such as dropout.
  - Be aware of augmentation for generative models (e.g., GANs). Experiments with them are not required.
  - MNIST is fine for sanity checks, but evaluation must use Fashion-MNIST or CIFAR-10.
