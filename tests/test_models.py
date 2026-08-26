"""Проверки новых архитектур и цикла обучения."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine import train_one_epoch
from src.model import build_model
from src.rapidnet import build_rapidnet_ti, load_rapidnet_pretrained


class CountingSGD(torch.optim.SGD):
    def __init__(self, params) -> None:
        super().__init__(params, lr=0.01)
        self.step_count = 0

    def step(self, closure=None):
        self.step_count += 1
        return super().step(closure)


class ModelFactoryTest(unittest.TestCase):
    def test_mambaout_forward_and_backward(self) -> None:
        model = build_model("mambaout_femto", pretrained=False)
        output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(output.shape, (1, 14))
        output.sum().backward()

    def test_rapidnet_forward_and_backward(self) -> None:
        model = build_model("rapidnet_ti", pretrained=False)
        output = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(output.shape, (2, 14))
        output.sum().backward()

    def test_pe_core_forward_and_backward(self) -> None:
        model = build_model(
            "vit_pe_core_tiny_patch16_384.fb",
            pretrained=False,
            model_kwargs={"img_size": 64},
        )
        output = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(output.shape, (1, 14))
        output.sum().backward()

    def test_rapidnet_pretrained_loader_ignores_heads(self) -> None:
        source = build_rapidnet_ti(num_classes=1000, pretrained=False)
        payload = {
            "state_dict_ema": {
                **source.state_dict(),
                "dist_head.weight": torch.zeros(1000, 512, 1, 1),
                "dist_head.bias": torch.zeros(1000),
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "rapidnet.pt"
            torch.save(payload, checkpoint)
            target = build_rapidnet_ti(num_classes=14, pretrained=False)
            load_rapidnet_pretrained(target, checkpoint)
        self.assertEqual(target.head.out_channels, 14)
        torch.testing.assert_close(target.stem.stem[0].weight, source.stem.stem[0].weight)

    def test_checkpoint_roundtrip(self) -> None:
        cases = (
            ("mambaout_femto", {}),
            ("rapidnet_ti", {}),
            ("vit_pe_core_tiny_patch16_384.fb", {"img_size": 64}),
        )
        for architecture, kwargs in cases:
            model = build_model(
                architecture, pretrained=False, model_kwargs=kwargs
            )
            restored = build_model(
                architecture, pretrained=False, model_kwargs=kwargs
            )
            restored.load_state_dict(model.state_dict())
            restored.eval()
            self.assertEqual(
                tuple(restored(torch.randn(1, 3, 64, 64)).shape),
                (1, 14),
            )


class TrainingLoopTest(unittest.TestCase):
    def test_partial_accumulation_group_updates_weights(self) -> None:
        images = torch.randn(5, 2)
        targets = torch.randn(5, 1)
        loader = DataLoader(TensorDataset(images, targets), batch_size=1)
        model = torch.nn.Linear(2, 1)
        optimizer = CountingSGD(model.parameters())

        train_one_epoch(
            model=model,
            loader=loader,
            criterion=torch.nn.MSELoss(),
            optimizer=optimizer,
            device=torch.device("cpu"),
            accum_steps=2,
        )

        self.assertEqual(optimizer.step_count, 3)


if __name__ == "__main__":
    unittest.main()
