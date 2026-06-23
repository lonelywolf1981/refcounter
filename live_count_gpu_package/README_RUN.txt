Portable package for live_count_app.py

Contents:
- live_count_app.py - web app for video checking and counting
- fridge_counter.py - shared counter primitives
- runs/detect/loading_v2-2/weights/best.pt - trained YOLO model
- 030626.mp4, 150626.mp4, pogruzka_20260622_091500_121700.mp4 - videos for checking
- run_gpu.ps1 - starts the web app on port 18091
- requirements.txt - Python dependencies

Install on Windows GPU host:

1. Open PowerShell in this folder.

2. Create and activate venv:

   python -m venv venv
   .\venv\Scripts\Activate.ps1

3. Install PyTorch with CUDA first.
   Use the command from https://pytorch.org/get-started/locally/ for your CUDA version.
   Example for CUDA 12.1:

   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

4. Install app dependencies:

   pip install -r requirements.txt

5. Start server:

   .\run_gpu.ps1

6. Open in browser:

   http://<GPU_HOST_IP>:18091

In the UI:
- Select Device = auto to use GPU when CUDA is available, otherwise CPU.
- Select Device = cuda:0 to force the first GPU.
- Select Device = cpu to force CPU.
- Use Open video file... to choose a video with the normal file dialog.
- Use Open weights file... to choose another .pt or .engine model with the normal file dialog.
- Enable Realtime mode to keep video time aligned with wall-clock time by skipping late frames.
- Use AI FPS to control how often YOLO/tracking runs in realtime mode.
- Use imgsz=640 or imgsz=736 for faster realtime processing; imgsz=960 is slower.
- Enable plate OCR only if easyocr is installed and you need plate text.
- OCR runs in a background worker so counting does not wait for plate recognition.
- Increase OCR interval to run OCR less often and improve speed.
- Keep OCR queue small to prevent OCR from falling far behind the video.

Default model path used by the app:

   runs\detect\loading_v2-2\weights\best.pt

Files chosen through the dialog are copied into selected_videos/ or selected_models/
inside this package before processing.

TensorRT engine exported for realtime from:

   H:\train_video\runs\detect\runs\detect\ch04_030626_150626_v3_yolo11s_960\weights\best.pt

Copied into this package as the default model:

   selected_models\ch04_030626_150626_v3_yolo11s_736.engine

Use imgsz=736 with this engine.
