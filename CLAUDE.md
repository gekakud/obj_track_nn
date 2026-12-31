# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A local PyQt6 desktop app that tracks one object through a video with Meta's SAM 2.1 video predictor. The user draws a box on one frame, and the app tracks forward and backward, draws a green mask overlay, plays the result, and exports it to MP4. It runs on macOS (Apple GPU via MPS when available) and Windows (CPU only). CUDA is not used.

## Environment and running

Two virtualenvs, one per OS (both gitignored):
- macOS: `.venv/` → `.venv/bin/python sam2_gui.py`
- Windows: `.venv-win/` → `.venv-win/Scripts/python.exe sam2_gui.py`

To open a video at startup, pass its path as the first argument. The launchers `Start SAM 2.1.cmd` (uses `pythonw.exe`, so there is no console) and `Start SAM 2.1.command` wrap these commands.

`official-sam2/` is a gitignored shallow clone of `facebookresearch/sam2`, installed editable with `SAM2_BUILD_CUDA=0`. Checkpoints go in `official-sam2/checkpoints/`. README.md has the full setup commands for each OS.

There are no tests, linter, or build step. To check a change, run the GUI with a short video.

## Architecture

Three modules. Long-running work runs in `QThread` subclasses that report back through `progress`/`failed` (and `result`) signals:

- `sam2_gui.py`: `TrackingWindow` (main window, state, playback) and `VideoView` (frame display plus box selection). Only one job (`self.job`) runs at a time. Cancelling and closing go through `requestInterruption()`. While a job runs, closing the window is deferred (`close_pending`) until the job's `finished` signal.
- `tracking.py`: `TrackingJob` runs SAM 2.1. `MODELS` maps UI names to (config yaml, checkpoint file).
- `video_export.py`: `ExportJob` pipes the overlay JPEGs to the bundled `imageio-ffmpeg` binary (H.264 plus the source's first audio track). It writes to a temp dir beside the destination, then swaps the file in.

Key design points that span files:

- **Sparse frame timeline.** `VideoFrames` samples the source at the requested fps. It always includes the first frame, the selected frame, and the last frame. `frames.indices` maps each sampled position to its source frame number. Playback (`advance_result`, using `bisect_right` on the indices) and export (`write_frames`) both hold each sampled frame until the next sampled frame's source index, so results play at the original speed.
- **Disk-backed frames.** Sampled frames are saved as JPEGs (downscaled so the long side is at most 960 px) in a `TemporaryDirectory`, grouped into subfolders of `FRAMES_PER_BATCH` (16). Tracking overwrites each JPEG with its overlaid result. The same `VideoFrames` object becomes `TrackingWindow.results`, which playback and export read. The temp dir lives as long as that object.
- **Bounded memory in SAM 2.** `predictor.init_state` loads only batch 0. `state["images"]` is then replaced with `FrameBatches`, which lazily loads one 16-frame batch at a time through `sam2.utils.misc.load_video_frames`. `propagate()` prunes `non_cond_frame_outputs` and `frames_tracked_per_obj` entries older than the model's memory window. These are tweaks to SAM 2's internal state. Re-check them if the `official-sam2` version changes.
- **Lazy heavy imports.** `torch` and `sam2` are imported inside `TrackingJob.track()` after `PYTORCH_ENABLE_MPS_FALLBACK=1` is set, because the variable must be set before torch loads. Do not move these imports to module level.
- `predictor.fill_hole_area = 0` because that post-processing step needs CUDA.
- The box from the GUI is normalized to 0–1 and scaled to the video size in `track()`.
- `main()` replaces a `None` stdout/stderr with devnull, because under `pythonw.exe` there is no console and SAM 2's progress bars would crash.
