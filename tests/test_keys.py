import torch

from wm.keys import bits_to_signs, random_bits, signs_to_bits


def test_bits_signs_round_trip():
    bits = random_bits(4, 16)
    assert bits.shape == (4, 16)
    assert torch.equal(signs_to_bits(bits_to_signs(bits)), bits)
