"""Frozen DAC-16kHz: encodes audio to the latent the INN works on, and decodes it back."""
import torch.nn as nn

from .attacks.signal import fix_length


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class FrozenDAC(nn.Module):
    def __init__(self, model_type="16khz"):
        super().__init__()
        import dac
        self.model = freeze(dac.DAC.load(dac.utils.download(model_type)))
        self.latent_dim = self.model.latent_dim
        self.hop = self.model.hop_length

    def train(self, mode=True):              # always stays in eval mode
        return super().train(False)

    def encode(self, x):
        """x (B, 1, T) -> continuous latent z (B, C, T'), before the quantizer."""
        T = x.shape[-1]
        x = nn.functional.pad(x, (0, (-T) % self.hop))
        return self.model.encoder(x)

    def decode(self, z, length):
        return fix_length(self.model.decoder(z), length)
