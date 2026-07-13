"""Реестр архитектур для сравнительного эксперимента.

Спеки для одного split при 224px: классические CNN, эффективные/мобильные CNN,
современные CNN и визуальные трансформеры. Используется run_model_zoo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    timm_name: str
    family: str
    source: str
    why: str
    drop_rate: float = 0.0


MODEL_ZOO: tuple[ModelSpec, ...] = (
    ModelSpec(
        slug="densenet121",
        timm_name="densenet121",
        family="CNN / DenseNet",
        source="Huang et al. 2017; CheXNet использует DenseNet-121 как базовую модель",
        why="Базовое семейство из референсного исследования по рентгенограммам.",
    ),
    ModelSpec(
        slug="densenet169",
        timm_name="densenet169",
        family="CNN / DenseNet",
        source="Huang et al. 2017; веса ImageNet из timm",
        why="Более глубокий вариант DenseNet для проверки ёмкости внутри базового семейства.",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="resnet50",
        timm_name="resnet50",
        family="CNN / ResNet",
        source="He et al. 2016; веса ImageNet из timm",
        why="Классическая residual-CNN как базовая модель с другим типом связей между слоями.",
    ),
    ModelSpec(
        slug="efficientnet_b0",
        timm_name="efficientnet_b0",
        family="Эффективная CNN",
        source="Tan and Le 2019; веса ImageNet из timm",
        why="Компактная compound-scaled CNN как сильная лёгкая точка сравнения.",
        drop_rate=0.2,
    ),
    ModelSpec(
        slug="efficientnetv2_rw_s",
        timm_name="efficientnetv2_rw_s",
        family="Эффективная CNN",
        source="Tan and Le 2021; веса ImageNet из timm",
        why="Современная эффективная CNN, уже проверенная в абляциях проекта.",
        drop_rate=0.3,
    ),
    ModelSpec(
        slug="convnext_tiny",
        timm_name="convnext_tiny",
        family="Современная CNN",
        source="Liu et al. 2022; веса ImageNet из timm",
        why="CNN, переосмысленная с учётом практик обучения и блоков эпохи трансформеров.",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="mobilenetv3_large_100",
        timm_name="mobilenetv3_large_100",
        family="Мобильная CNN",
        source="Howard et al. 2019; веса ImageNet из timm",
        why="Лёгкая мобильная архитектура для оценки компромисса скорость/качество.",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="vit_tiny_patch16_224",
        timm_name="vit_tiny_patch16_224",
        family="Vision Transformer",
        source="Dosovitskiy et al. 2020; веса ImageNet из timm",
        why="Базовый ViT для сравнения patch-token transformer-подхода с CNN.",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="deit_tiny_patch16_224",
        timm_name="deit_tiny_patch16_224",
        family="Vision Transformer",
        source="Touvron et al. 2021; веса ImageNet из timm",
        why="Экономный по данным вариант ViT, особенно релевантный для малой выборки.",
        drop_rate=0.1,
    ),
    ModelSpec(
        slug="swin_tiny_patch4_window7_224",
        timm_name="swin_tiny_patch4_window7_224",
        family="Иерархический transformer",
        source="Liu et al. 2021; веса ImageNet из timm",
        why="Оконный иерархический transformer с более сильным индуктивным смещением для изображений.",
        drop_rate=0.1,
    ),
)


def selected_specs(only: list[str] | None = None, limit: int | None = None) -> list[ModelSpec]:
    """Возвращает выбранные спеки по slug или timm-имени, сохраняя порядок MODEL_ZOO."""
    specs = list(MODEL_ZOO)
    if only:
        wanted = set(only)
        specs = [s for s in specs if s.slug in wanted or s.timm_name in wanted]
    if limit is not None:
        specs = specs[:limit]
    return specs


def write_model_zoo_report(path: str | Path, pretrained: bool = True) -> None:
    """Пишет markdown-таблицу обоснования выбранных архитектур."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pretrained_text = "Да" if pretrained else "Нет"
    lines = ["# Реестр архитектур для сравнения\n"]
    lines.append(
        "Все модели создаются через `timm.create_model(..., num_classes=14)`; "
        "классификационная голова заменяется на 14 независимых sigmoid-логитов. "
        f"Предобучение ImageNet: `{pretrained_text}`."
    )
    lines.append("")
    lines.append("| Модель | Семейство | Источник | Предобучена | Зачем включена |")
    lines.append("|---|---|---|---|---|")
    for spec in MODEL_ZOO:
        lines.append(
            f"| `{spec.timm_name}` | {spec.family} | {spec.source} | "
            f"{pretrained_text} | {spec.why} |"
        )
    lines.append("")
    lines.append(
        "Ансамбль строится отдельно как усреднение вероятностей: берутся "
        "sigmoid-вероятности top-K моделей, выбранных по macro-AUROC на валидации, "
        "и затем финально оцениваются на test-выборке."
    )
    path.write_text("\n".join(lines), encoding="utf-8")
