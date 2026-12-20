# WARDROBE AI — собственные нейросети

## Что именно является нашим

- `WardrobeTryOn` — собственная условная diffusion U-Net архитектура в `training/wardrobe_tryon_model.py`.
- `train_wardrobe_tryon.py` — обучение с нуля: случайная инициализация, без импортированных try-on весов.
- `Wardrobe Vision` — обучение сегментационной архитектуры с `pretrained=False`; конечные веса должны появиться только после реального обучения.
- Никакие чужие готовые try-on checkpoints не загружаются.

## Данные для обучения примерки

Для каждой строки JSONL нужны три согласованных изображения:
- `person` — исходное фото человека в исходной одежде;
- `garment` — фото выбранной вещи отдельно (flat-lay или каталожное);
- `target` — фото ТОГО ЖЕ человека в выбранной вещи.

Пути в манифесте относительны к `--data-root`. Пример:
```json
{"person":"person/0001.jpg","garment":"garment/0001.jpg","target":"target/0001.jpg","split":"train"}
{"person":"person/0002.jpg","garment":"garment/0002.jpg","target":"target/0002.jpg","split":"val"}
```

Пары должны быть юридически разрешены для обучения и коммерческого использования. Не используйте случайные несвязанные фотографии: без корректных пар модель не научится переносить вещь.

## Запуск

```bash
pip install torch torchvision pillow ultralytics
python training/train_wardrobe_vision_from_scratch.py --data training/data/data.yaml --device 0
python training/train_wardrobe_tryon.py --data-root /path/to/paired-data --manifest /path/to/manifest.jsonl --device cuda
python training/infer_wardrobe_tryon.py --checkpoint runs/wardrobe-tryon/best.pt --person person.jpg --garment garment.jpg --output result.png
```

## Важные ограничения

- Архитектура и код созданы для WARDROBE AI, но checkpoint не существует до завершения обучения.
- Нельзя честно заявить о качестве примерки по одному лишь факту наличия training script.
- Для полноценной примерки необходимы тысячи/десятки тысяч качественных согласованных пар, раздельные train/validation/test, права на все изображения и мощная GPU.
- Текущий минимальный diffusion baseline обучается на RGB-триплетах и не содержит ещё отдельного pose/segmentation control. Это первая собственная версия архитектуры, а не финальное качество коммерческого стилиста.
- Не включать в APK до обучения, оценки и оптимизации; не отправлять пользовательские фотографии в облако.


## Original WARDROBE VISION architecture

The project includes `training/wardrobe_vision_model.py`, an original U-Net semantic-segmentation architecture with 14 output labels (background + 13 garment classes), initialized from random weights. Train with `training/train_wardrobe_vision_unet.py`; test with `training/infer_wardrobe_vision.py`. This is a separate from-scratch architecture, not a third-party checkpoint. The previous YOLO pipeline remains as an experimental baseline only.
