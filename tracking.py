import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage


CHECKPOINTS = Path(__file__).resolve().parent / "official-sam2/checkpoints"
MODELS = {
    "Tiny": ("sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "Small": ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "Base Plus": ("sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "Large": ("sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}
FRAMES_PER_BATCH = 16


def preview_image(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class VideoFrames:
    """Keep compressed frames on disk for tracking and result playback."""

    def __init__(self):
        self.directory = TemporaryDirectory(prefix="sam2-video-")
        self.indices = []

    def batch_path(self, index):
        return Path(self.directory.name) / str(index // FRAMES_PER_BATCH)

    def path(self, index):
        return self.batch_path(index) / f"{index:08d}.jpg"

    def append(self, source_index, frame):
        index = len(self.indices)
        if index % FRAMES_PER_BATCH == 0:
            self.batch_path(index).mkdir()
        height, width = frame.shape[:2]
        scale = min(1.0, 960 / max(height, width))
        if scale < 1.0:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        self.write(index, frame)
        self.indices.append(source_index)

    def write(self, index, frame):
        if not cv2.imwrite(str(self.path(index)), frame):
            raise RuntimeError("Could not save a temporary frame. Check free disk space.")


class FrameBatches:
    """Expose a single timeline to SAM 2 while keeping one batch of tensors in memory."""

    def __init__(self, frames, image_size, first_batch):
        self.frames = frames
        self.image_size = image_size
        self.batch = first_batch
        self.batch_number = 0

    def __getitem__(self, index):
        from sam2.utils.misc import load_video_frames

        number, offset = divmod(index, FRAMES_PER_BATCH)
        if number != self.batch_number:
            self.batch, _, _ = load_video_frames(
                str(self.frames.batch_path(index)), self.image_size, offload_video_to_cpu=True
            )
            self.batch_number = number
        return self.batch[offset]


class TrackingJob(QThread):
    action = "Tracking"
    progress = pyqtSignal(str)
    result = pyqtSignal(object, float)
    failed = pyqtSignal(str)

    def __init__(self, path, selected_index, box, source_fps, requested_fps, parent=None, *, model="Tiny"):
        super().__init__(parent)
        self.path = path
        self.selected_index = selected_index
        self.box = box
        self.source_fps = source_fps
        self.fps = min(requested_fps or source_fps, source_fps)
        self.model = model
        self.device = "cpu"

    @property
    def device_name(self):
        return "Apple GPU" if self.device == "mps" else "CPU"

    def run(self):
        try:
            self.track()
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error) or type(error).__name__)

    def extract_frames(self, frames):
        capture = cv2.VideoCapture(self.path)
        try:
            if not capture.isOpened():
                raise RuntimeError("Could not reopen the selected video.")
            current = 0
            sample = 0
            target = 0
            while not self.isInterruptionRequested():
                ok, frame = capture.read()
                if not ok:
                    break
                if current == target or current == self.selected_index:
                    frames.append(current, frame)
                if current == target:
                    sample += 1
                    target = round(sample * self.source_fps / self.fps)
                last_frame = frame
                current += 1
                if current % 100 == 0:
                    self.progress.emit(f"Preparing video… {current:,} source frames read")
            if self.isInterruptionRequested():
                return
            if current <= self.selected_index:
                raise RuntimeError("The video ended before the selected frame could be decoded.")
            if frames.indices[-1] != current - 1:
                frames.append(current - 1, last_frame)
        finally:
            capture.release()

    def track(self):
        config, filename = MODELS[self.model]
        checkpoint = CHECKPOINTS / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {self.model} checkpoint. Download {filename} into {CHECKPOINTS}.")
        start_time = perf_counter()
        self.progress.emit("Preparing video frames…")
        frames = VideoFrames()
        self.extract_frames(frames)
        if self.isInterruptionRequested():
            return

        # Must be set before torch is imported: run operations MPS lacks on the CPU.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.progress.emit(f"Loading Meta SAM 2.1 {self.model} on {self.device_name}…")
        torch.set_num_threads(min(6, os.cpu_count() or 1))
        if self.isInterruptionRequested():
            return
        predictor = build_sam2_video_predictor(f"configs/sam2.1/{config}", str(checkpoint), device=self.device)
        predictor.fill_hole_area = 0  # This optional post-processing step needs CUDA.
        self.progress.emit(f"Initializing {len(frames.indices):,} frames…")
        with torch.inference_mode():
            state = predictor.init_state(str(frames.batch_path(0)), offload_video_to_cpu=True)
            state["images"] = FrameBatches(frames, predictor.image_size, state["images"])
            state["num_frames"] = len(frames.indices)
            if self.isInterruptionRequested():
                return
            width, height = state["video_width"], state["video_height"]
            box = np.asarray(self.box, dtype=np.float32)
            box *= [width, height, width, height]
            selected = frames.indices.index(self.selected_index)
            predictor.add_new_points_or_box(state, frame_idx=selected, obj_id=1, box=box)
            self.propagate(predictor, state, frames, selected)
        if not self.isInterruptionRequested():
            self.result.emit(frames, perf_counter() - start_time)

    def propagate(self, predictor, state, frames, selected):
        # Keep the prompt and every past frame the model can still attend to.
        history = max(predictor.max_obj_ptrs_in_encoder,
                      predictor.num_maskmem * predictor.memory_temporal_stride_for_eval)
        outputs = state["output_dict_per_obj"][0]["non_cond_frame_outputs"]
        tracked = state["frames_tracked_per_obj"][0]
        completed = 0
        for reverse in (False, True):
            if reverse and selected == 0:
                break
            predictions = predictor.propagate_in_video(state, start_frame_idx=selected, reverse=reverse)
            for index, _, masks in predictions:
                if self.isInterruptionRequested():
                    return
                if reverse and index == selected:
                    continue
                expired = index + history if reverse else index - history
                outputs.pop(expired, None)
                tracked.pop(expired, None)
                frame = cv2.imread(str(frames.path(index)))
                mask = masks[0, 0].cpu().numpy() > 0
                color = (80, 220, 50)
                frame[mask] = np.rint(0.55 * frame[mask] + 0.45 * np.asarray(color)).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame, contours, -1, color, 2)
                frames.write(index, frame)
                completed += 1
                self.progress.emit(f"Tracked {completed:,} of {len(frames.indices):,} frames…")
