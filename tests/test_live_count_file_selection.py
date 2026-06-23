import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import sys


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "live_count_gpu_package"
sys.path.insert(0, str(PACKAGE_DIR))

from live_count_app import discover_models, discover_videos, resolve_device, save_uploaded_file


class FakeUpload:
    def __init__(self, filename: str, content: bytes = b"data"):
        self.filename = filename
        self.file = BytesIO(content)


class LiveCountFileSelectionTests(unittest.TestCase):
    def test_discovers_video_files_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "camera.mp4").write_bytes(b"")
            nested = root / "nested"
            nested.mkdir()
            (nested / "clip.MKV").write_bytes(b"")
            (nested / "notes.txt").write_text("ignore")

            self.assertEqual(discover_videos(root), ["camera.mp4", "nested/clip.MKV"])

    def test_discovers_model_weights_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "runs" / "detect" / "exp" / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"")
            (weights / "best.engine").write_bytes(b"")
            (root / "model.onnx").write_bytes(b"")

            self.assertEqual(
                discover_models(root),
                ["runs/detect/exp/weights/best.engine", "runs/detect/exp/weights/best.pt"],
            )

    def test_resolves_auto_device_to_cuda_when_available(self):
        self.assertEqual(resolve_device("auto", cuda_available_func=lambda: True), "0")

    def test_resolves_auto_device_to_cpu_when_cuda_unavailable(self):
        self.assertEqual(resolve_device("auto", cuda_available_func=lambda: False), "cpu")

    def test_saves_uploaded_file_with_safe_name(self):
        with tempfile.TemporaryDirectory(dir=PACKAGE_DIR) as tmp:
            destination = Path(tmp)
            saved = save_uploaded_file(FakeUpload("bad name.mp4", b"video"), destination, {".mp4"})

            self.assertTrue(saved.endswith("/bad_name.mp4"))
            self.assertEqual((PACKAGE_DIR / saved).read_bytes(), b"video")

    def test_rejects_uploaded_file_with_unsupported_extension(self):
        with tempfile.TemporaryDirectory(dir=PACKAGE_DIR) as tmp:
            with self.assertRaises(ValueError):
                save_uploaded_file(FakeUpload("weights.onnx"), Path(tmp), {".pt"})


if __name__ == "__main__":
    unittest.main()
