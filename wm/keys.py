"""Payload bits <-> signs."""
import torch


def random_bits(B, K=16, device="cpu"):
    return torch.randint(0, 2, (B, K), device=device)


def bits_to_signs(bits):
    """bit 1 -> +1, bit 0 -> -1."""
    return bits.float() * 2 - 1


def signs_to_bits(scores):
    return (scores > 0).long()
