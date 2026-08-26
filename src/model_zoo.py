"""Реестр архитектур, включённых в итоговое сравнение."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    timm_name: str
    family: str
    year: int
    config_path: str
    checkpoint_path: str
    drop_rate: float = 0.0
    model_kwargs: tuple[tuple[str, object], ...] = ()


MODEL_ZOO: tuple[ModelSpec, ...] = (
    ModelSpec(
        slug="densenet121",
        timm_name="densenet121",
        family="DenseNet",
        year=2017,
        config_path="configs/baseline.yaml",
        checkpoint_path="models/baseline_densenet121.pt",
    ),
    ModelSpec(
        slug="densenet169",
        timm_name="densenet169",
        family="DenseNet",
        year=2017,
        config_path="configs/improved.yaml",
        checkpoint_path="models/improved_densenet169.pt",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="efficientnetv2_rw_s",
        timm_name="efficientnetv2_rw_s",
        family="EfficientNetV2",
        year=2021,
        config_path="configs/effnetv2.yaml",
        checkpoint_path="models/improved_effnetv2_s.pt",
        drop_rate=0.3,
    ),
    ModelSpec(
        slug="mambaout_femto",
        timm_name="mambaout_femto",
        family="Gated CNN",
        year=2025,
        config_path="configs/mambaout.yaml",
        checkpoint_path="models/modern_mambaout_femto.pt",
    ),
    ModelSpec(
        slug="rapidnet_ti",
        timm_name="rapidnet_ti",
        family="Mobile CNN",
        year=2025,
        config_path="configs/rapidnet.yaml",
        checkpoint_path="models/modern_rapidnet_ti.pt",
    ),
    ModelSpec(
        slug="pe_core_tiny",
        timm_name="vit_pe_core_tiny_patch16_384.fb",
        family="Vision Transformer",
        year=2025,
        config_path="configs/pe_core.yaml",
        checkpoint_path="models/modern_pe_core_tiny.pt",
        model_kwargs=(("img_size", 224),),
    ),
)


def selected_specs(
    only: list[str] | None = None,
    limit: int | None = None,
) -> list[ModelSpec]:
    """Возвращает выбранные архитектуры в порядке реестра."""
    specs = list(MODEL_ZOO)
    if only:
        wanted = set(only)
        specs = [s for s in specs if s.slug in wanted or s.timm_name in wanted]
    if limit is not None:
        specs = specs[:limit]
    return specs
