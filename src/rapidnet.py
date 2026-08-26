"""RapidNet-Ti для multi-label классификации.

Архитектура адаптирована из официальной реализации RapidNet (Apache-2.0):
https://github.com/mmunir127/RapidNet-Official
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from timm.layers import DropPath


class Stem(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_dim, output_dim // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(output_dim // 2),
            nn.GELU(),
            nn.Conv2d(output_dim // 2, output_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(output_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class DepthwiseSeparable(nn.Module):
    def __init__(self, channels: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = channels * expansion
        self.pw1 = nn.Conv2d(channels, hidden, 1)
        self.norm1 = nn.BatchNorm2d(hidden)
        self.act1 = nn.GELU()
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.norm2 = nn.BatchNorm2d(hidden)
        self.act2 = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, channels, 1)
        self.norm3 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.norm1(self.pw1(x)))
        x = self.act2(self.norm2(self.dw(x)))
        return self.norm3(self.pw2(x))


class InvertedResidual(nn.Module):
    def __init__(self, channels: int, drop_path: float) -> None:
        super().__init__()
        self.dws = DepthwiseSeparable(channels)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.layer_scale_1 = nn.Parameter(1e-5 * torch.ones(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.layer_scale_1 * self.dws(x))


class DilatedConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.nn = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.nn_2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=3, dilation=3),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nn(x) + self.nn_2(x)


class RepCPE(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pe = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe(x) + x


class ConvFFN(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels * 4
        self.conv = nn.Sequential()
        self.conv.add_module(
            "conv",
            nn.Conv2d(
                channels, channels, 7, padding=3, groups=channels, bias=False
            ),
        )
        self.norm1 = nn.BatchNorm2d(channels)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.norm2 = nn.BatchNorm2d(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.norm3 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.conv(x))
        x = self.act(self.norm2(self.fc1(x)))
        return self.norm3(self.fc2(x))


class MLDC(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.cpe = RepCPE(channels)
        self.fc1 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
        )
        self.graph_conv = DilatedConv(channels)
        self.fc2 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.graph_conv(self.fc1(self.cpe(x))))


class MLDCBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float) -> None:
        super().__init__()
        self.mixer = MLDC(channels)
        self.ffn = ConvFFN(channels)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.layer_scale_1 = nn.Parameter(1e-5 * torch.ones(channels, 1, 1))
        self.layer_scale_2 = nn.Parameter(1e-5 * torch.ones(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.layer_scale_1 * self.mixer(x))
        return x + self.drop_path(self.layer_scale_2 * self.ffn(x))


class Downsample(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class RapidNet(nn.Module):
    def __init__(
        self,
        blocks: tuple[tuple[int, int], ...],
        channels: tuple[int, ...],
        num_classes: int,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        block_count = sum(local + global_ for local, global_ in blocks)
        drop_paths = torch.linspace(0, drop_path_rate, block_count).tolist()
        drop_index = 0

        self.stem = Stem(3, channels[0])
        stages: list[nn.Module] = []
        for stage_index, (local_count, global_count) in enumerate(blocks):
            stage: list[nn.Module] = []
            if stage_index > 0:
                stage.append(Downsample(channels[stage_index - 1], channels[stage_index]))
            for _ in range(local_count):
                stage.append(InvertedResidual(channels[stage_index], drop_paths[drop_index]))
                drop_index += 1
            for _ in range(global_count):
                stage.append(MLDCBlock(channels[stage_index], drop_paths[drop_index]))
                drop_index += 1
            stages.append(nn.Sequential(*stage))
        self.backbone = nn.Sequential(*stages)
        self.prediction = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels[-1], 512, 1),
            nn.BatchNorm2d(512),
            nn.GELU(),
            nn.Dropout(drop_rate),
        )
        self.head = nn.Conv2d(512, num_classes, 1)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prediction(self.forward_features(x))
        return self.head(x).flatten(1)


def load_rapidnet_pretrained(model: RapidNet, checkpoint_path: str | Path) -> None:
    """Загружает ImageNet-бэкбон без классификационных голов."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("state_dict_ema", checkpoint.get("state_dict", checkpoint))
    backbone_state = {
        key: value
        for key, value in state.items()
        if not key.startswith(("head.", "dist_head."))
    }
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    allowed_missing = {"head.weight", "head.bias"}
    if set(missing) != allowed_missing or unexpected:
        raise RuntimeError(
            "Чекпойнт RapidNet несовместим: "
            f"missing={list(missing)}, unexpected={list(unexpected)}"
        )


def build_rapidnet_ti(
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.0,
) -> RapidNet:
    """Создаёт RapidNet-Ti с одной головой на 14 логитов."""
    model = RapidNet(
        blocks=((2, 0), (2, 0), (6, 2), (2, 2)),
        channels=(32, 64, 112, 224),
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    if pretrained:
        local_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "pretrained"
            / "RapidNet_Ti.pth"
        )
        if not local_path.exists():
            from huggingface_hub import hf_hub_download

            local_path = Path(
                hf_hub_download(
                    repo_id="SLDGroup/RapidNet",
                    filename="RapidNet_Ti.pth",
                )
            )
        load_rapidnet_pretrained(model, local_path)
    return model
