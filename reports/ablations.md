# Абляционное исследование

Эпох на прогон: 4. Уникальных обученных конфигов: 7 (общие конфиги кэшируются).

| Группа | Вариант | Arch | Size | Loss | Aug | macroAUROC | +TTA | hard-mean |
|---|---|---|---|---|---|---|---|---|
| 1. Архитектура | densenet121 | densenet121 | 224 | weighted_bce | True | 0.692 | 0.700 | 0.575 |
| 1. Архитектура | densenet169 | densenet169 | 224 | weighted_bce | True | 0.751 | 0.756 | 0.575 |
| 1. Архитектура | efficientnetv2_s | efficientnetv2_rw_s | 224 | weighted_bce | True | 0.701 | 0.711 | 0.554 |
| 2. Разрешение | 224px | densenet121 | 224 | weighted_bce | True | 0.692 | 0.700 | 0.575 |
| 2. Разрешение | 256px | densenet121 | 256 | weighted_bce | True | 0.693 | 0.700 | 0.600 |
| 3. Loss | bce | densenet121 | 224 | bce | True | 0.664 | 0.671 | 0.622 |
| 3. Loss | weighted_bce | densenet121 | 224 | weighted_bce | True | 0.692 | 0.700 | 0.575 |
| 3. Loss | focal | densenet121 | 224 | focal | True | 0.672 | 0.690 | 0.557 |
| 4. Аугментации | aug_off | densenet121 | 224 | weighted_bce | False | 0.692 | 0.680 | 0.615 |
| 4. Аугментации | aug_on | densenet121 | 224 | weighted_bce | True | 0.692 | 0.700 | 0.575 |

## Анализ трудных классов
Трудные классы (Infiltration, Pneumonia, Nodule) остаются основным резервом прироста. Колонка `hard-mean` показывает, как меняется качество на этих классах при смене архитектуры, разрешения и функции потерь. Абсолютные значения ниже финальных из-за короткого обучения (4 эпохи на прогон); в этой таблице важнее относительные тренды.