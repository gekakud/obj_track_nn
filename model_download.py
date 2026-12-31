from urllib.request import urlopen

from PyQt6.QtCore import QThread, pyqtSignal

from tracking import CHECKPOINTS, MODELS

CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"


class DownloadJob(QThread):
    action = "Download"
    progress = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self.saved = False

    def run(self):
        filename = MODELS[self.model][1]
        destination = CHECKPOINTS / filename
        # Download to a .part file so a failed or cancelled download leaves no broken checkpoint.
        partial = destination.with_name(filename + ".part")
        try:
            CHECKPOINTS.mkdir(parents=True, exist_ok=True)
            with urlopen(CHECKPOINT_URL + filename, timeout=30) as response, partial.open("wb") as output:
                total = int(response.headers.get("Content-Length") or 0)
                received = 0
                last_percent = -1
                while chunk := response.read(1 << 20):
                    if self.isInterruptionRequested():
                        break
                    output.write(chunk)
                    received += len(chunk)
                    percent = received * 100 // total if total else -1
                    if percent != last_percent:
                        size = f"{received / 1e6:,.0f} of {total / 1e6:,.0f} MB" if total else f"{received / 1e6:,.0f} MB"
                        self.progress.emit(f"Downloading {self.model} model… {size}")
                        last_percent = percent
            if self.isInterruptionRequested():
                partial.unlink(missing_ok=True)
                return
            if total and received != total:
                raise RuntimeError("The download was incomplete. Try again.")
            partial.replace(destination)
            self.saved = True
        except Exception as error:
            partial.unlink(missing_ok=True)
            if not self.isInterruptionRequested():
                self.failed.emit(str(error) or type(error).__name__)
