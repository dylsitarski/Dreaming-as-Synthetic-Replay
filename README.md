# Dreaming as Synthetic Replay

COMS 5730 (Machine Learning), Group 2, Fall 2026

Can a separate "dream" phase improve how well a neural network generalizes? In this phase the network trains on distorted and recombined versions of its training data. The idea comes from Erik Hoel's *Overfitted Brain Hypothesis*.

**Research question:** What properties must synthetic replay have to improve generalization?

**Hypothesis:** As dream distortion increases, test performance of an overfit model first **improves** and then **degrades**, once the distortion stops carrying meaningful information. If so, there is an optimal distortion strength.

## Experimental setup (planned)

1. **Wake phase:** train a classifier with a dataset size and model capacity chosen so that it measurably overfits.
2. **Dream phase:** continue training on synthetic replay produced by different strategies:
   - noise (Gaussian, salt-and-pepper, …)
   - transformations (affine, elastic, blur, …)
   - recombinations (interpolation / mixup-style blends, patch mixing, …)
3. **Measure** test accuracy and the generalization gap against **distortion strength**, for each strategy.
4. **Compare** against standard baselines: no regularization, standard data augmentation, dropout, weight decay.
5. **Optional:** check whether dreaming helps more when training data is limited.

**Datasets:** MNIST, for sanity checks only. **Fashion-MNIST and/or CIFAR-10** for the real evaluation, which the professor requires.

## Repository layout

```
docs/          proposal, professor feedback, references, meeting notes
src/dreamreplay/  library code (data, models, dream strategies, training loop)
configs/       experiment configs (one file per run/sweep)
experiments/   scripts that launch sweeps
notebooks/     exploration & plotting
results/       metrics/plots (large artifacts are git-ignored)
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Running the wake-phase baseline

```bash
python experiments/run_baseline.py --config configs/baseline_fmnist.yaml --seeds 0 1 2
python experiments/plot_history.py results/baseline_fmnist
```

The first run downloads the dataset to `data/`. On CPU, 3 seeds take about 8 minutes.

## Running the regularization baselines

Dropout (three rates) and weight decay with AdamW (five strengths), 3 seeds each. Each run takes
about 2 minutes on a laptop CPU.

```bash
python experiments/run_baseline.py --config configs/baseline_fmnist_dropout.yaml --seeds 0 1 2
python experiments/run_baseline.py --config configs/baseline_fmnist_wd.yaml --seeds 0 1 2
python experiments/summarize.py results/baseline_fmnist results/baseline_fmnist_dropout results/baseline_fmnist_wd
```

Four more techniques, 3 strengths and 3 seeds each: standard data augmentation (random shifts and
flips), label smoothing, mixup, and CutMix. They are set under `train` in each config
(`augment: {name: ...}` and `label_smoothing`), and implemented in `src/dreamreplay/augment.py`.

```bash
for t in augment label_smoothing mixup cutmix; do
  python experiments/run_baseline.py --config configs/baseline_fmnist_$t.yaml --seeds 0 1 2
done
python experiments/summarize.py results/baseline_fmnist results/baseline_fmnist_augment \
  results/baseline_fmnist_label_smoothing results/baseline_fmnist_mixup results/baseline_fmnist_cutmix
```

`summarize.py` also reports early stopping: test accuracy at the epoch with the best validation
accuracy, read from the logs of each run.

A config with a `sweep` block trains one run per value and saves each under
`results/<name>/<key>=<value>/`. `summarize.py` prints a Markdown table and marks the value with the
best mean validation accuracy. Report that value's test accuracy, so test data never picks the
setting.

## Running the dream phase

The dream phase continues training from the wake-phase checkpoints, so run the wake baseline
first. Then run a dream strategy over a sweep of distortion strengths:

```bash
python experiments/run_dream.py --config configs/dream_fmnist_noise_fresh_opt.yaml --seeds 0 1 2
python experiments/plot_sweep.py results/dream_fmnist_noise_fresh_opt
python experiments/summarize.py results/baseline_fmnist results/dream_fmnist_noise_fresh_opt
```

Each run loads the model from `results/baseline_fmnist/seed<k>/wake.pt` and continues for 20
dream epochs (80 in total). The optimizer starts fresh with the wake phase's settings, because
the restored Adam state causes a sharp accuracy drop. Set `dream.optimizer: restore` to continue
with the wake phase's optimizer state instead (as `configs/dream_fmnist_noise.yaml` does). In each batch, a fraction `rho` of the images stays clean and
the rest are dreamed: distorted with strength 0 (unchanged) to 1 (no class information left).
Dreamed images keep their original labels, or get the frozen wake model's soft predictions with
`labels: teacher`. Strength 0 is the clean-continuation control: 20 more epochs on clean data.
Strategies live in `src/dreamreplay/dream.py`; add one by writing a function
`(x, y, strength, gen, num_classes) -> (x, target)` and registering it in `STRATEGIES`.

Recombination dreams build each dreamed image from patches of other training images: the image
is cut into a 4 x 4 grid, and each patch is replaced, with probability `strength`, by the same
patch of a randomly chosen other image. `patch_recombine` labels the result by content (each
class weighted by the share of the area it supplied, as in CutMix), and
`patch_recombine_keep_label` keeps the original label, as noise dreams do:

```bash
python experiments/run_dream.py --config configs/dream_fmnist_recombine.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_recombine_keep_label.yaml --seeds 0 1 2
```

The committed `patch_recombine` results have 8 seeds. To reproduce seeds 3 to 7, first train
their wake models with `run_baseline.py --config configs/baseline_fmnist.yaml --seeds 3 4 5 6 7`,
then pass the same seeds to `run_dream.py`.

`cutmix_box` is the late-CutMix control: one square box from one other image, covering a fraction
`strength` of the image, labels mixed by area. `dream_fmnist_recombine_rerun.yaml` repeats the
recombination sweep from the same wake checkpoints, so the two compare seed by seed:

```bash
python experiments/run_dream.py --config configs/dream_fmnist_cutmix_box.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_recombine_rerun.yaml --seeds 0 1 2 3 4 5 6 7
```

To compare with CutMix at the same 80-epoch budget, train CutMix for 60 and 80 epochs, then run
dreams (or, with strength 0, clean epochs) on the 60-epoch CutMix models:

```bash
python experiments/run_baseline.py --config configs/baseline_fmnist_cutmix_wake.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_cutmix_80.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_cutmix_wake_recombine.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_cutmix_wake_clean_restore.yaml --seeds 0 1 2 3 4 5 6 7
```

Transformation dreams blur (`gaussian_blur`) or elastically warp (`elastic`) each dreamed image.
Their strength 1 is calibrated so the wake models score about 28% on transformed test images
(blur sigma 8 px; elastic displacement with 8 px RMS, smoothed with sigma 3 px). To run them in
both orders, dreams after the wake phase, or transformed training first and clean epochs after:

```bash
python experiments/run_dream.py --config configs/dream_fmnist_blur.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_elastic.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_blur_then_clean.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_elastic_then_clean.yaml --seeds 0 1 2 3 4 5 6 7
```

In a baseline config, `augment: {name: dream, strategy: ..., strength: ..., rho: ...}` uses any
dream strategy as a training augmentation, and `train.clean_epochs` adds clean epochs after the
augmented ones (with the same optimizer). `summary.json` then also records the model before the
clean epochs under `before_clean`.

`train.cycles` splits the augmented and clean epochs into that many alternating cycles (both
counts must be divisible by it). To compare 1–20 cycles of distorted and clean training:

```bash
python experiments/run_baseline.py --config configs/baseline_fmnist_cutmix_alternating.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_elastic_alternating.yaml --seeds 0 1 2 3 4 5 6 7
```

`data.class_counts: {9: 20}` keeps only 20 training images of class 9 (the rest of the split is
unchanged), and `dream.oversample: true` repeats rare-class images in the dream phase until every
class is as large as the largest. `train.oversample: true` does the same in every epoch of a
`run_baseline.py` run. `dream.clean_epochs` adds clean epochs after the dream phase. To run the single-class scarcity arms (shown for ankle boot;
replace `boot` with `trouser` for the other rare class):

```bash
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_rare_boot_continue.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_rare_boot_recombine.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_rare_boot_elastic.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot_elastic_then_clean.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot_cutmix_then_clean.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot_elastic_then_clean_oversampled.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot_oversampled.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_baseline.py --config configs/baseline_fmnist_rare_boot_elastic_oversampled.yaml --seeds 0 1 2 3 4 5 6 7
python experiments/run_dream.py --config configs/dream_fmnist_rare_boot_elastic_then_clean.yaml --seeds 0 1 2 3 4 5 6 7
```

Each `summary.json` records the final test confusion matrix (`test_confusion[true][predicted]`).

Data-free dreams use no training data in the dream phase: each batch is made from the model
alone, by inverting it from random pixels toward random classes (`source: invert`) or as plain
random pixels (`source: noise`, the control). The model then trains toward the dreamed class
(`labels: class`) or toward uniform targets (`labels: uniform`, unlearning), with an optional
weight anchor to the wake model:

```bash
python experiments/run_dream.py --config configs/dream_fmnist_invert_unlearn.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_invert_smooth_unlearn.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_noise_unlearn.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_invert_reinforce.yaml --seeds 0 1 2
python experiments/show_inverted_dreams.py results/baseline_fmnist/seed0 docs/figures/inverted_dreams.png
```

VAE dreams come from a conditional VAE trained on each seed's training images in the wake phase;
the dream phase only sees its samples (`source: vae`, latent `temperature` as the strength):

```bash
python experiments/train_vae.py --config configs/vae_fmnist.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_vae_class.yaml --seeds 0 1 2
python experiments/run_dream.py --config configs/dream_fmnist_vae_teacher.yaml --seeds 0 1 2
```

Label noise: `data.label_noise: 0.2` gives 20% of the training images a random wrong label (val and
test stay correct, and the images are the same as without noise). With clean labels the wake
model's test accuracy never falls during training; with wrong labels to memorize, it should. One
script runs the whole study (noisy wake models, four dream phases, three 80-epoch controls) in
parallel lanes, with `OMP_NUM_THREADS=3`; run everything on one computer:

```bash
python experiments/run_label_noise.py --check          # seed 0 wake only: does test accuracy fall?
python experiments/compare_label_noise.py --check
python experiments/run_label_noise.py                  # 8 seeds in 3 lanes (--lanes, --seeds)
python experiments/compare_label_noise.py              # accuracy, early stopping, memorized wrong labels
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow.
