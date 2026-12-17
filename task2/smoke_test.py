from unittest.mock import patch

import torch
from torch import nn

from .models import CustomResNet18


def main() -> None:
    with patch("torch.load", side_effect=AssertionError("Model initialization must not load weights")):
        torch.manual_seed(42)
        model = CustomResNet18().eval()
        torch.manual_seed(43)
        other_model = CustomResNet18()
        for layer, other_layer in zip(model.modules(), other_model.modules(), strict=True):
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                assert torch.isfinite(layer.weight).all()
                assert layer.weight.std() > 0
                assert not torch.equal(layer.weight, other_layer.weight)
            if isinstance(layer, nn.BatchNorm2d):
                assert torch.all(layer.weight == 1)
                assert torch.all(layer.bias == 0)
            if isinstance(layer, nn.Linear):
                assert torch.all(layer.bias == 0)

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (2, 200), logits.shape
        assert torch.isfinite(logits).all()

    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"CPU smoke test passed: {tuple(x.shape)} -> {tuple(logits.shape)}, {parameters:,} parameters")


if __name__ == "__main__":
    main()
