# Train Video Loading Counter

YOLO dataset utilities and a FastAPI live-counting app for detecting loaded fridge boxes at a cargo opening.

## What Is Tracked

- Python source for counting, OCR helpers, realtime scheduling, and video analysis.
- Unit tests under `tests/` and `live_count_gpu_package/test_loading_gate_counter.py`.
- YOLO config and label metadata under `yolo/`.
- Run instructions and PowerShell launch scripts.

## What Is Not Tracked

Large local assets are intentionally excluded from git:

- raw videos (`*.mp4`, `*.avi`, etc.)
- model weights/exports (`*.pt`, `*.engine`, `*.onnx`)
- generated training/prediction output (`runs/`)
- virtual environments (`venv/`)
- dataset images and local selected media/models
- logs and OCR debug output

Keep those files on the training machine or store them in external artifact storage. If the project later needs versioned large assets, use Git LFS deliberately.

## Live App

Use the project venv, then start the app:

```powershell
.\venv\Scripts\Activate.ps1
cd live_count_gpu_package
.\run_gpu.ps1
```

Open:

```text
http://127.0.0.1:18091/
```

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
.\venv\Scripts\python.exe -m unittest live_count_gpu_package\test_loading_gate_counter.py
```

## Training

The canonical YOLO dataset config is `yolo/data.yaml`. The image files are local assets and are not tracked by git.
