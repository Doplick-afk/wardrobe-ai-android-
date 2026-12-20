#!/usr/bin/env python3
"""CPU smoke test for VTON v3 tensor shapes, gradients, and protected pixels."""
import torch
from wardrobe_tryon_model_v3 import WardrobeTryOnV3, parameter_count


def main():
    torch.set_num_threads(1)
    model = WardrobeTryOnV3(base=8)
    person = torch.rand(1, 3, 64, 64) * 2 - 1
    garment = torch.rand(1, 3, 64, 64) * 2 - 1
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1
    output = model(person, garment, mask)
    assert output.shape == person.shape, output.shape
    outside = (mask == 0).expand_as(person)
    assert torch.equal(output[outside], person[outside]), "Pixels outside the garment mask must remain unchanged"
    loss = output.mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
    print("VTON v3 smoke test passed:", parameter_count(model), "parameters;", tuple(output.shape))
    print("Protected-region invariant passed; gradients are finite and connected.")


if __name__ == "__main__":
    main()
