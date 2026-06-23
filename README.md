# RefCounter

Система для подсчета загружаемых холодильников по видео: YOLO-детекция, трекинг, веб-интерфейс для проверки результата и локальные инструменты для подготовки/обучения модели.

Проект ориентирован на Windows + NVIDIA GPU, но большая часть кода работает как обычное Python-приложение.

## Возможности

- Детекция классов `fridge_box`, `cargo_opening`, `license_plate`.
- Автоматический подсчет холодильников при входе в зону загрузки.
- Защита от ложных дублей при смене `track_id`.
- Подтверждение события несколькими наблюдениями внутри зоны.
- Realtime-режим с диагностикой отставания: фактический AI FPS, lag, skipped frames.
- Ручная корректировка счетчика по машине.
- OCR номерных знаков, если установлен `easyocr`.
- Логирование UID-кандидатов для разбора спорных срабатываний.
- Unit-тесты для счетчика, планировщика realtime, OCR и вспомогательной логики.

## Структура

```text
.
├── live_count_gpu_package/      # FastAPI веб-приложение для проверки видео
│   ├── live_count_app.py        # UI, обработка видео, YOLO/tracking, API
│   ├── fridge_counter.py        # базовые структуры счетчика
│   ├── run_gpu.ps1              # запуск сервера
│   └── requirements.txt
├── tests/                       # unit-тесты основной логики
├── yolo/                        # каноническая YOLO-разметка и metadata
│   ├── data.yaml
│   ├── frame_manifest.json
│   └── labels/
├── analyze_videos.py            # локальный анализ видео
├── dedupe_count_events.py       # анализ/дедупликация событий счета
└── AGENTS.md                    # инструкции по работе с репозиторием
```

## Что не хранится в git

Крупные и генерируемые артефакты намеренно исключены:

- видео: `*.mp4`, `*.avi`, `*.mov`, `*.mkv`;
- веса и экспорты моделей: `*.pt`, `*.engine`, `*.onnx`;
- результаты обучения/предикта: `runs/`;
- виртуальное окружение: `venv/`;
- изображения датасета: `yolo/images/`;
- выбранные локальные модели/видео в `live_count_gpu_package/selected_*`;
- логи, OCR debug, cache-файлы;
- распакованные экспериментальные датасеты `yolo_ch04_*`.

Если нужно версионировать большие файлы, лучше подключать Git LFS осознанно, а не класть их обычным git-коммитом.

## Быстрый старт

Создайте и активируйте окружение:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Установите зависимости:

```powershell
pip install -r live_count_gpu_package\requirements.txt
```

Для GPU-режима сначала установите PyTorch под вашу CUDA-версию командой с официальной страницы PyTorch, затем проверьте окружение:

```powershell
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

## Запуск веб-приложения

```powershell
cd live_count_gpu_package
.\run_gpu.ps1
```

Откройте:

```text
http://127.0.0.1:18091/
```

В интерфейсе можно выбрать видео, модель, `imgsz`, realtime-режим, `AI FPS`, ROI и OCR.

## Практические настройки realtime

Начальная конфигурация для проверки:

- `imgsz=736`
- `AI FPS=8-12`
- `Device=auto` или `cuda:0`
- OCR выключен, если номерные знаки не нужны

Строка диагностики в UI показывает:

```text
AI 9.8 fps | lag 0.20s max 1.12s | skipped 0
```

Если `skipped` растет или lag часто красный, модель не успевает в realtime. Обычно помогает снизить `imgsz`, отключить OCR или уменьшить `AI FPS`.

## Тесты

Из корня репозитория:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
```

Отдельные тесты пакета веб-приложения:

```powershell
cd live_count_gpu_package
..\venv\Scripts\python.exe -m unittest test_loading_gate_counter.py
```

## YOLO-датасет

Канонический конфиг:

```text
yolo/data.yaml
```

Классы:

```text
fridge_box
cargo_opening
license_plate
```

Формат label-файлов стандартный YOLO:

```text
class x_center y_center width height
```

Координаты нормализованы относительно размеров изображения.

## Обучение модели

Пример запуска обучения:

```powershell
cd yolo
yolo detect train model=..\yolo11s.pt data=data.yaml epochs=100 imgsz=960 batch=16 patience=20 device=0 name=loading_v1
```

Для дообучения используйте `.pt` веса предыдущей лучшей модели, а не `.engine`:

```powershell
cd yolo
yolo detect train model=..\runs\detect\loading_v1\weights\best.pt data=data.yaml epochs=50 imgsz=960 batch=16 patience=15 device=0 name=loading_finetune_extra_video
```

## Проверка предиктов

```powershell
yolo detect predict model=runs\detect\loading_v1\weights\best.pt source=images\val imgsz=960 conf=0.25 save=True
```

После обучения смотрите:

- `runs/detect/<run>/results.csv`;
- сохраненные pred-картинки;
- ложные пропуски `fridge_box`;
- ложные `cargo_opening`;
- дубли счетчика в `live_count_gpu_package/logs/uid_candidates.csv`.

## Рабочий процесс с новым видео

1. Нарезать кадры из нового видео.
2. Разметить те же классы.
3. Добавить изображения и labels в train/val split.
4. Проверить соответствие `images/*` и `labels/*`.
5. Дообучить модель от актуального `best.pt`.
6. Проверить результат через веб-приложение и prediction output.

## Репозиторий

Первичный репозиторий содержит код, тесты, инструкции и YOLO label metadata. Большие локальные артефакты остаются на машине обучения и исключаются через `.gitignore`.
