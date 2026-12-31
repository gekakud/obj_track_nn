import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PyQt6.QtCore import QThread, pyqtSignal


class ExportJob(QThread):
    action = "Export"
    progress = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, source, destination, frames, fps, parent=None):
        super().__init__(parent)
        self.source = Path(source)
        self.destination = Path(destination)
        self.frames = frames
        self.fps = fps
        self.saved = False

    def run(self):
        try:
            if self.destination.exists() and self.destination.samefile(self.source):
                raise ValueError("Choose a different file to keep your source video.")
            # Write beside the destination so a failed or cancelled export leaves it intact.
            with TemporaryDirectory(dir=self.destination.parent, prefix="sam2-export-") as folder:
                output = Path(folder) / "result.mp4"
                self.encode(output)
                if not self.isInterruptionRequested():
                    output.replace(self.destination)
                    self.saved = True
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error) or type(error).__name__)

    def encode(self, output):
        from imageio_ffmpeg import get_ffmpeg_exe

        total = self.frames.indices[-1] + 1
        command = [
            get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-xerror",
            "-f", "image2pipe", "-framerate", str(self.fps), "-vcodec", "mjpeg", "-i", "pipe:0",
            "-i", str(self.source.resolve()), "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-t", str(total / self.fps), "-movflags", "+faststart", str(output),
        ]
        log = output.with_suffix(".log")
        with log.open("wb") as errors, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as encoder:
            try:
                self.write_frames(encoder.stdin, total)
                encoder.stdin.close()
            except BrokenPipeError:
                # FFmpeg reports encoding failures on stderr.
                pass
            except Exception:
                encoder.kill()
                raise
            if self.isInterruptionRequested():
                encoder.kill()
                return
            while encoder.poll() is None:
                if self.isInterruptionRequested():
                    encoder.kill()
                    return
                self.msleep(50)
        if encoder.returncode:
            detail = log.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(detail[-500:] or "FFmpeg could not encode the video.")

    def write_frames(self, stream, total):
        indices = self.frames.indices
        last_percent = -1
        for index, start in enumerate(indices):
            # Hold each overlay until the next sample, including off-grid prompt frames.
            end = indices[index + 1] if index + 1 < len(indices) else total
            data = self.frames.path(index).read_bytes()
            if not data:
                raise RuntimeError(f"Missing result for frame {start + 1}.")
            for _ in range(start, end):
                if self.isInterruptionRequested():
                    return
                stream.write(data)
            percent = end * 100 // total
            if percent != last_percent:
                self.progress.emit(f"Exporting MP4… {percent}%")
                last_percent = percent
