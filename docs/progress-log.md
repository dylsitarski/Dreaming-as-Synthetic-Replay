# Progress log

The professor asked to be kept updated on what we have tried and which references we are using. Add the newest entry at the top.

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
