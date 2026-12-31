import math
import os
import sys
from bisect import bisect_right
from pathlib import Path
from time import perf_counter

import cv2
from PyQt6.QtCore import QPointF, QRectF, QSizeF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from model_download import DownloadJob
from tracking import CHECKPOINTS, MODELS, TrackingJob, preview_image
from video_export import ExportJob


class VideoView(QWidget):
    selection_changed = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 245)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = QImage()
        self.box = None
        self.anchor = None
        self.corner = None
        self.selectable = False

    def set_frame(self, image, box=None, selectable=False):
        self.image = image
        self.box = box
        self.anchor = self.corner = None
        self.selectable = selectable and not image.isNull()
        cursor = Qt.CursorShape.CrossCursor if self.selectable else Qt.CursorShape.ArrowCursor
        self.setCursor(cursor)
        self.update()

    def image_rect(self):
        size = QSizeF(self.image.size()).scaled(QSizeF(self.size()), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2,
                      size.width(), size.height())

    def image_position(self, position):
        rect = self.image_rect()
        return QPointF(min(1, max(0, (position.x() - rect.x()) / rect.width())),
                       min(1, max(0, (position.y() - rect.y()) / rect.height())))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#161d25"))
        if self.image.isNull():
            painter.setPen(QColor("#becbd8"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a video to choose an object")
            return
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        box = self.box
        if self.anchor is not None:
            box = self.drag_box()
        if box is not None:
            left, top, right, bottom = box
            painter.setPen(QPen(QColor("#6df2ad"), 2))
            painter.drawRect(QRectF(rect.x() + left * rect.width(), rect.y() + top * rect.height(),
                                    (right - left) * rect.width(), (bottom - top) * rect.height()))

    def drag_box(self):
        rect = QRectF(self.anchor, self.corner).normalized()
        return rect.left(), rect.top(), rect.right(), rect.bottom()

    def mousePressEvent(self, event):
        if (self.selectable and event.button() == Qt.MouseButton.LeftButton
                and self.image_rect().contains(event.position())):
            self.anchor = self.corner = self.image_position(event.position())
            self.update()

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self.corner = self.image_position(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.anchor is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.corner = self.image_position(event.position())
        left, top, right, bottom = self.drag_box()
        self.anchor = self.corner = None
        rect = self.image_rect()
        if (right - left) * rect.width() >= 4 and (bottom - top) * rect.height() >= 4:
            self.box = left, top, right, bottom
            self.selection_changed.emit(self.box)
        self.update()


class TrackingWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM 2.1 Video Tracking")
        self.resize(940, 650)
        self.capture = None
        self.path = None
        self.source_box = None
        self.source_fps = 0.0
        self.source_count = 0
        self.source_index = 0
        self.source_image = QImage()
        self.results = None
        self.job = None
        self.cancel_pending = False
        self.close_pending = False
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.advance_result)

        self.view = VideoView()
        self.view.selection_changed.connect(self.set_selection)
        self.open_button = QPushButton("Open video…")
        self.open_button.clicked.connect(self.open_video)
        self.filename = QLabel("No video selected")
        self.filename.setTextFormat(Qt.TextFormat.PlainText)
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.model = QComboBox()
        self.model.addItems(list(MODELS))
        self.model.setToolTip("Choose a SAM 2.1 model for the next tracking run.")
        self.model.currentTextChanged.connect(self.change_model)
        self.download_button = QPushButton("Download")
        self.download_button.clicked.connect(self.download_model)
        self.download_button.setToolTip("Download the selected SAM 2.1 model.")
        self.export_button = QPushButton("Export MP4…")
        self.export_button.clicked.connect(self.export_video)
        self.export_button.setToolTip("Save the full tracking result at original speed with source audio when available.")
        self.sample_rate = QSpinBox()
        self.sample_rate.setRange(1, 60)
        self.sample_rate.setValue(3)
        self.sample_rate.setToolTip("Higher values give smoother results and take longer.")
        self.every_frame = QCheckBox("Analyze every frame")
        self.every_frame.toggled.connect(self.refresh_controls)
        self.track_button = QPushButton("Track object")
        self.track_button.clicked.connect(self.start_tracking)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_job)
        self.play_button = QPushButton("Play result")
        self.play_button.clicked.connect(self.toggle_playback)
        self.speed = QComboBox()
        for value in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0):
            self.speed.addItem(f"{value:g}×", value)
        self.speed.setCurrentIndex(self.speed.findData(1.0))
        self.speed.currentIndexChanged.connect(self.reset_playback_clock)
        self.show_result = QCheckBox("Show tracking result")
        self.show_result.toggled.connect(self.switch_timeline)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.valueChanged.connect(self.seek)
        self.position = QLabel("")
        self.status = QLabel("Select a video to begin.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)

        header = QHBoxLayout()
        header.addWidget(self.open_button)
        header.addWidget(self.filename, 1)
        header.addWidget(QLabel("SAM 2.1 model"))
        header.addWidget(self.model)
        header.addWidget(self.download_button)
        header.addWidget(self.export_button)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Frames to analyze per second"))
        controls.addWidget(self.sample_rate)
        controls.addWidget(self.every_frame)
        controls.addWidget(self.track_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        playback = QHBoxLayout()
        playback.addWidget(self.play_button)
        playback.addWidget(QLabel("Speed"))
        playback.addWidget(self.speed)
        playback.addWidget(self.timeline, 1)
        playback.addWidget(self.position)
        playback.addWidget(self.show_result)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        layout.addLayout(header)
        layout.addWidget(self.view, 1)
        layout.addLayout(playback)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        self.setCentralWidget(panel)
        self.refresh_controls()

    def refresh_controls(self):
        idle = self.job is None
        source = not self.show_result.isChecked()
        self.open_button.setEnabled(idle)
        self.model.setEnabled(idle)
        missing = not (CHECKPOINTS / MODELS[self.model.currentText()][1]).is_file()
        self.download_button.setEnabled(idle and missing)
        self.export_button.setEnabled(self.results is not None and idle)
        self.speed.setEnabled(self.results is not None and idle)
        self.timeline.setEnabled(self.capture is not None and idle)
        self.show_result.setEnabled(bool(self.results) and idle)
        self.play_button.setEnabled(bool(self.results) and idle)
        self.every_frame.setEnabled(idle and source)
        self.sample_rate.setEnabled(idle and source and not self.every_frame.isChecked())
        self.track_button.setEnabled(idle and source and self.source_box is not None)
        self.cancel_button.setEnabled(not idle and not self.cancel_pending)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All files (*)")
        if path:
            self.load_video(path)

    def load_video(self, path):
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, first = capture.read()
        if not ok or not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count < 1:
            capture.release()
            QMessageBox.warning(self, "Video unavailable", "Could not read this video or its frame timing.")
            return
        self.stop_playback()
        if self.capture is not None:
            self.capture.release()
        self.capture = capture
        self.path = str(path)
        self.filename.setText(Path(path).name)
        self.filename.setToolTip(str(path))
        self.source_fps = fps
        self.source_count = int(count)
        self.source_index = 0
        self.source_image = preview_image(first)
        self.source_box = None
        self.results = None
        self.show_result.setText("Show tracking result")
        self.show_result.blockSignals(True)
        self.show_result.setChecked(False)
        self.show_result.blockSignals(False)
        self.switch_timeline(False)
        self.status.setText("Move to a frame where the object is visible, then drag a box around it.")

    def set_selection(self, box):
        self.source_box = box
        self.refresh_controls()
        self.status.setText("Object selected. Tracking will cover the full video.")

    def change_model(self, model):
        self.show_result.setChecked(False)
        self.refresh_controls()
        if self.source_box is not None:
            self.status.setText(f"Click Track object to run {model} on the selected object.")

    def switch_timeline(self, show_result):
        self.stop_playback()
        self.timeline.blockSignals(True)
        count = len(self.results.indices) if show_result else self.source_count
        self.timeline.setRange(0, max(0, count - 1))
        self.timeline.setValue(0 if show_result else self.source_index)
        self.timeline.blockSignals(False)
        self.seek(self.timeline.value())
        self.refresh_controls()

    def seek(self, index):
        if self.show_result.isChecked():
            self.display_result(index)
            self.reset_playback_clock()
            return
        if self.capture is None:
            return
        if index != self.source_index:
            if self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                ok, frame = self.capture.read()
                if ok:
                    self.source_index = index
                    self.source_image = preview_image(frame)
                    self.source_box = None
                    self.status.setText("Drag a box around the object on this frame.")
                else:
                    self.status.setText("Could not read the requested frame.")
            else:
                self.status.setText("This video could not seek to the requested frame.")
        self.view.set_frame(self.source_image, self.source_box, self.job is None)
        self.set_position(self.source_index)
        self.refresh_controls()

    def display_result(self, index):
        image = QImage(str(self.results.path(index)))
        if image.isNull():
            self.stop_playback()
            self.status.setText("Could not read the saved tracking result.")
            return
        self.view.set_frame(image)
        self.set_position(self.results.indices[index])

    def set_position(self, index):
        minutes, seconds = divmod(index / self.source_fps, 60)
        self.position.setText(f"{int(minutes):02d}:{seconds:05.2f}   Frame {index + 1:,}")

    def start_tracking(self):
        if self.source_box is None or self.job is not None:
            return
        requested_fps = self.source_fps if self.every_frame.isChecked() else self.sample_rate.value()
        job = TrackingJob(self.path, self.source_index, self.source_box, self.source_fps,
                          requested_fps, self, model=self.model.currentText())
        job.result.connect(self.show_tracking_result)
        self.start_job(job)

    def export_video(self):
        if self.results is None or self.job is not None:
            return
        self.stop_playback()
        source = Path(self.path)
        dialog = QFileDialog(self, "Export tracking result", str(source.parent), "MP4 video (*.mp4)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("mp4")
        dialog.selectFile(f"{source.stem}_tracked.mp4")
        if not dialog.exec():
            return
        destination = Path(dialog.selectedFiles()[0])
        if destination.suffix.lower() != ".mp4":
            self.status.setText("Choose a filename ending in .mp4.")
            return
        self.status.setText("Preparing MP4 export…")
        self.start_job(ExportJob(source, destination, self.results, self.source_fps, self))

    def download_model(self):
        if self.job is None:
            self.start_job(DownloadJob(self.model.currentText(), self))

    def start_job(self, job):
        self.job = job
        job.progress.connect(self.job_progress)
        job.failed.connect(self.job_failed)
        job.finished.connect(self.job_finished)
        self.seek(self.timeline.value())
        self.refresh_controls()
        job.start()

    def cancel_job(self):
        self.cancel_pending = True
        self.job.requestInterruption()
        self.status.setText("Cancelling after the current operation…")
        self.refresh_controls()

    def job_progress(self, message):
        if not self.cancel_pending:
            self.status.setText(message)

    def job_failed(self, message):
        self.job_progress(f"{self.job.action} failed. {message}")

    def show_tracking_result(self, frames, elapsed):
        if self.cancel_pending:
            return
        self.results = frames
        self.show_result.setText(f"Show {self.job.model} result")
        self.status.setText(f"{self.job.model} analyzed {len(frames.indices):,} frames in {elapsed:.1f} s on {self.job.device_name}.")
        self.show_result.setChecked(True)

    def job_finished(self):
        job = self.job
        self.job = None
        job.deleteLater()
        if self.close_pending:
            self.close()
            return
        if isinstance(job, ExportJob) and job.saved:
            self.status.setText(f"Saved {job.destination}")
        elif isinstance(job, DownloadJob) and job.saved:
            self.status.setText(f"{job.model} model downloaded.")
        elif self.cancel_pending:
            self.status.setText(f"{job.action} cancelled.")
        self.cancel_pending = False
        self.seek(self.timeline.value())
        self.refresh_controls()

    def stop_playback(self):
        self.timer.stop()
        self.play_button.setText("Play result")

    def toggle_playback(self):
        if self.timer.isActive():
            self.stop_playback()
            return
        self.show_result.setChecked(True)
        if self.timeline.value() == self.timeline.maximum():
            self.timeline.setValue(0)
        self.play_button.setText("Pause")
        self.timer.start(1)
        self.reset_playback_clock()

    def reset_playback_clock(self):
        if self.timer.isActive():
            self.playback_start = perf_counter()
            self.playback_frame = self.results.indices[self.timeline.value()]
            self.advance_result()

    def advance_result(self):
        # Use source timestamps to keep pace even if decoding takes longer than a frame.
        indices = self.results.indices
        rate = self.source_fps * self.speed.currentData()
        frame = self.playback_frame + (perf_counter() - self.playback_start) * rate
        index = bisect_right(indices, frame) - 1
        if index != self.timeline.value():
            self.timeline.blockSignals(True)
            self.timeline.setValue(index)
            self.timeline.blockSignals(False)
            self.display_result(index)
        if frame >= indices[-1] + 1:
            self.stop_playback()
            return
        next_frame = indices[index + 1] if index + 1 < len(indices) else indices[-1] + 1
        deadline = self.playback_start + (next_frame - self.playback_frame) / rate
        self.timer.setInterval(max(1, math.ceil(1000 * (deadline - perf_counter()))))

    def closeEvent(self, event):
        if self.job is not None:
            self.close_pending = True
            self.cancel_job()
            event.ignore()
            return
        if self.capture is not None:
            self.capture.release()
        self.results = None
        super().closeEvent(event)


def main():
    # Windows pythonw has no console, but SAM 2's progress bars expect a stream.
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")

    app = QApplication(sys.argv[:1])
    window = TrackingWindow()
    if len(sys.argv) > 1:
        window.load_video(sys.argv[1])
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
