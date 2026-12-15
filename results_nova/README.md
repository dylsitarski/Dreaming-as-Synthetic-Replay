# Runs on one node of the Nova cluster

These results were run on one node of Iowa State's Nova cluster (32 CPU cores), with the
configurations in `configs/` and the code on this branch, so that every dream type and the
training-set-size study are compared on the same computer. Results differ by up to about 0.2
points between computers, so compare these runs only with each other.

- The dream runs start from the wake checkpoints of `results/baseline_fmnist` (the same
  models whose metrics are committed there), copied to the cluster.
- The 500- and 8,000-image wake models (`baseline_fmnist_size`) were trained on the cluster.
- Every run used one seed per process with 2 threads, for example:

      python experiments/run_dream.py --config configs/dream_fmnist_input_dropout.yaml --seeds 0 1 2 3 4 5 6 7
      python experiments/run_baseline.py --config configs/baseline_fmnist_size.yaml --seeds 0 1 2 3 4 5 6 7

  with `--out results_nova` in place of the default `results`.

Contents (8 seeds each): the strength sweeps of noise, sparse (input dropout), blur, elastic,
patch recombination, its two controls (original labels; mixed labels on unchanged images),
late CutMix, and interpolation dreams; and the training-set-size study (wake models with 500
and 8,000 images, recombination dreams at strength 0 and 0.35 on them, and CutMix followed by
clean training at 500, 2,000, and 8,000 images).
