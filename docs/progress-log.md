# Progress log

The professor asked to be kept updated on what we have tried and which references we are using. Add the newest entry at the top.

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
