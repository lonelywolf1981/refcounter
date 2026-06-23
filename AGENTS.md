# Repository Guidelines

## Project Structure & Module Organization

This workspace contains a YOLO object-detection dataset and local training artifacts. The canonical dataset is under `yolo/`: `data.yaml` defines paths and class names, `images/train` and `images/val` contain frames, and `labels/train` and `labels/val` contain matching YOLO annotation files. `yolo/frame_manifest.json` records frame provenance. Root-level `video.mp4` and `video2.mp4` are source videos. Model weights such as `yolo11s.pt` and `yolo26n.pt` are local inputs, while `runs/` contains generated training or prediction output.

## Build, Test, and Development Commands

Activate the local Python environment before running ML commands:

```powershell
.\venv\Scripts\Activate.ps1
```

Install or update the main runtime dependency:

```powershell
pip install ultralytics
```

Check the training environment:

```powershell
nvidia-smi
yolo checks
python -c "import torch; print(torch.cuda.is_available())"
```

Train from the dataset:

```powershell
cd yolo
yolo detect train model=..\yolo11s.pt data=data.yaml epochs=100 imgsz=960 batch=16 patience=20 device=0 name=loading_v1
```

Validate visually with prediction output:

```powershell
yolo detect predict model=runs\detect\loading_v1\weights\best.pt source=images\val imgsz=960 conf=0.25 save=True
```

## Coding Style & Naming Conventions

Keep dataset metadata in YAML with two-space indentation. Preserve YOLO label format: one object per line as `class x_center y_center width height`, normalized to image dimensions. Use lowercase class names with underscores, matching `data.yaml` (`fridge_box`, `cargo_opening`, `license_plate`). Keep generated run names descriptive, for example `loading_v1` or `loading_yolo11s_960`.

## Testing Guidelines

Before training, verify every image split has matching labels:

```powershell
Get-ChildItem yolo\images\train | Measure-Object
Get-ChildItem yolo\labels\train | Measure-Object
Get-ChildItem yolo\images\val | Measure-Object
Get-ChildItem yolo\labels\val | Measure-Object
```

After training, inspect metrics in `runs/detect/<run>/results.csv` and review saved predictions for missed detections and false positives.

## Commit & Pull Request Guidelines

No Git history is present in this workspace. Use concise, imperative commit messages if the project is placed under version control, such as `Add YOLO dataset guide` or `Update training parameters`. Pull requests should summarize dataset or training changes, list command outputs or metrics, and note any large files added or intentionally excluded.

## Security & Configuration Tips

Do not commit `venv/`, `runs/`, raw videos, or large `.pt` weights unless explicitly required. When moving the dataset between hosts, update `yolo/data.yaml` so `path` points to the local dataset location.
