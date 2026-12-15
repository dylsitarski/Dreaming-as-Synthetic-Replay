"""A small conditional VAE: the dream generator learned in the wake phase.

The VAE is trained on the wake phase's training images (the only time it sees data). In the dream
phase, the classifier sees only its samples: draw z from N(0, temperature^2 I), pick a class, and
decode. Temperature 1 samples the learned distribution; above 1 the dreams drift further from the
training data, below 1 they stay closer to typical images.

The encoder and decoder both receive the class as a one-hot vector, so a sample comes with the
class the VAE meant it to be.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ConditionalVAE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        image_size: int,
        latent: int = 16,
        width: int = 32,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        if image_size % 4:
            raise ValueError(f"image_size must be divisible by 4, got {image_size}")
        self.num_classes, self.latent = num_classes, latent
        self.side = image_size // 4
        flat = 2 * width * self.side**2
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, width, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(width, 2 * width, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.enc_fc = nn.Sequential(nn.Linear(flat + num_classes, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec_fc = nn.Sequential(
            nn.Linear(latent + num_classes, hidden),
            nn.ReLU(),
            nn.Linear(hidden, flat),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2 * width, width, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(width, in_channels, 4, 2, 1),
        )
        self.width = width

    def _onehot(self, y: torch.Tensor) -> torch.Tensor:
        return F.one_hot(y, self.num_classes).float()

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_fc(torch.cat([self.encoder(x), self._onehot(y)], 1))
        return self.mu(h), self.logvar(h)

    def decode_logits(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(torch.cat([z, self._onehot(y)], 1))
        return self.decoder(h.view(-1, 2 * self.width, self.side, self.side))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode_logits(z, y), mu, logvar

    @torch.no_grad()
    def sample(
        self, classes: torch.Tensor, temperature: float, gen: torch.Generator
    ) -> torch.Tensor:
        """Pixels in [0, 1] for each class in `classes`, with z ~ N(0, temperature^2 I)."""
        z = torch.randn((len(classes), self.latent), generator=gen).to(classes.device)
        return self.decode_logits(temperature * z, classes).sigmoid()


def vae_loss(
    model: ConditionalVAE, pixels: torch.Tensor, y: torch.Tensor, beta: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-image negative ELBO (Bernoulli likelihood on pixels in [0, 1]), with its two parts."""
    logits, mu, logvar = model(pixels, y)
    recon = F.binary_cross_entropy_with_logits(logits, pixels, reduction="sum") / len(y)
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum() / len(y)
    return recon + beta * kl, recon, kl
