# References

When you add a paper, include a one-line note on why it matters to us.

## Motivation
- Hoel, E. (2021). *The overfitted brain: Dreams evolved to assist generalization.* Patterns, 2(5).

## Data augmentation (baselines; the professor asked us to look into these)
- Shorten & Khoshgoftaar (2019). *A survey on image data augmentation for deep learning.*
- Zhang et al. (2018). *mixup: Beyond empirical risk minimization.*
- Yun et al. (2019). *CutMix.*
- DeVries & Taylor (2017). *Cutout.*
- Cubuk et al. (2019/2020). *AutoAugment* / *RandAugment.*
- Hendrycks et al. (2020). *AugMix.*

## Regularization
- Srivastava et al. (2014). *Dropout.*
- Szegedy et al. (2016). *Rethinking the Inception architecture for computer vision.* Introduces label smoothing, which we test as a fix for the baseline's overconfidence.
- Loshchilov & Hutter (2019). *Decoupled weight decay regularization.* Why the weight-decay baseline uses AdamW: Adam's built-in L2 penalty is rescaled per parameter, so it does not decay weights evenly.

## Generative models (for awareness only)
- Goodfellow et al. (2014). *Generative adversarial nets.*

## Replay and sleep-inspired learning
- (to find) Generative replay in continual learning, e.g. Shin et al. (2017), *Continual learning with deep generative replay.*
- (to find) Sleep-like unsupervised replay, e.g. Tadros et al. (2022), Nature Communications.
