# FASHN VTON 1.5 — экспериментальная интеграция WARDROBE AI

Дата: 2026-12-21.

## Решение

Вместо дальнейшего обучения неудачной v3 выбран FASHN VTON 1.5 — полноценная image-to-image модель, принимающая фото человека и отдельное фото одежды. Она поддерживает tops / bottoms / one-pieces и maskless / segmentation-free режим. Основные код и веса опубликованы под Apache-2.0; вес основной модели около 2 GB.

## Важное исправление по лицензии parser

Официальный FASHN pipeline по умолчанию использует FASHN Human Parser, основанный на SegFormer с NVIDIA Source Code License, ограничивающей использование research/evaluation. Я проверил исходный код preprocessing: при `segmentation_free=True` функция подготовки фото человека сразу возвращает исходное изображение; при `garment_photo_type='flat-lay'` функция подготовки вещи тоже сразу возвращает исходное изображение. То есть parser output не используется в этом конкретном сценарии, хотя upstream pipeline всё равно его загружает.

Чтобы убрать ненужную и ограниченную зависимость, в этой ветке создан `training/patch_fashn_parser_free.py`. Он:
- удаляет импорт, инициализацию и вызовы FASHN Human Parser;
- удаляет `fashn-human-parser` из зависимостей;
- пропускает скачивание parser weights;
- заменяет неиспользуемые segmentation labels нулевыми массивами;
- разрешает только `segmentation_free=True` и `garment_photo_type='flat-lay'`, иначе завершает работу ошибкой.

Это не является юридическим заключением. Остальные зависимости, model weights, атрибуция и права на коммерческое распространение всё равно должны быть проверены отдельно. В частности, данный обход не подходит для фото одежды, надетой на другом человеке, и не должен применяться к режиму с масками.

## Запуск теста

Открой Colab notebook `training/WARDROBE_AI_FASHN_VTON_15_TEST.ipynb`.

1. Включи GPU.
2. Notebook клонирует официальный FASHN репозиторий.
3. Применяет parser-free patch до установки пакета.
4. Устанавливает зависимости и скачивает основную VTON модель + DWPose ONNX веса; restricted parser не скачивается.
5. Просит фото человека и отдельное фото вещи (flat-lay).
6. Запускает `TryOnPipeline` с `segmentation_free=True` и выводит результат.

Параметр `num_timesteps` можно менять: 20 быстрее, 30 сбалансировано, 50 — приоритет качества. Снижение шагов не гарантирует снижение пикового потребления VRAM.

## Android ограничения

Это пока PyTorch + CUDA pipeline, не Android AAR/ONNX/TFLite. Модель MMDiT имеет hidden size 1280, 10 attention heads, 8 double-stream blocks, 16 single-stream blocks, 4 patch-mixer blocks и итеративный sampling. Прямой экспорт в ONNX и упаковка 2 GB весов в APK не являются готовым решением. Нужны экспорт, поддержка attention/RoPE, численная сверка, quantization, оптимизация памяти и физические тесты телефона. Отдельно нужно адаптировать DWPose.

Не включать Android примерку до выполнения всех gates: визуально подтверждённые реальные пары, валидные лицензии, проверенный runtime, работа offline на физическом телефоне, замеры памяти/скорости/нагрева.

## Критерии визуального прохождения

- вещь узнаваемо соответствует исходной фотографии (цвет, принт, форма);
- правильная посадка на теле, сохранена форма вещи;
- лицо, волосы, руки и фон не искажены без причины;
- нет размытого пятна или цветного прямоугольника вместо ткани;
- результат повторяется на разных людях и предметах одежды.

Пока Colab запуск не выполнен, качество не подтверждено. Пока Android тест не пройден, локальная примерка на телефоне не считается готовой.

## Источники

- https://github.com/fashn-AI/fashn-vton-1.5
- https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/pipeline.py
- https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/preprocessing/agnostic.py
- https://raw.githubusercontent.com/fashn-AI/fashn-vton-1.5/main/src/fashn_vton/tryon_mmdit.py
- https://github.com/fashn-AI/fashn-human-parser
- https://github.com/NVlabs/SegFormer/blob/master/LICENSE
