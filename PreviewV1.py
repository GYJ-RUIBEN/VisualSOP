"""
文件名称：PreviewV1.py
文件作用：用本地冻结的初版模型查看图片检测结果。
主要输入：已发布的预览权重和独立测试图，或用户选择的本地图片。
主要输出：原图、标注图和检测置信度。
依赖模块：PyQt6、Ultralytics、OpenCV、Project。
在整个项目中的位置：无摄像头的试用入口。
"""
import argparse
import json
import logging
from pathlib import Path

from Project import CLASSES, ROOT, configure_process

configure_process()
import cv2
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from DataProcess.Check import read_image

WEIGHT = ROOT / "Weights" / "preview_v1.pt"
MANIFEST = ROOT / "Results" / "PreviewV1" / "release.json"


class ImageInference(QThread):
    """缓存本地模型，推理结束后回传图像与检测结果。"""
    ready = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)

    def __init__(self, resolution):
        super().__init__()
        self.resolution = resolution
        self.source = None
        self.model = None

    def predict(self, source):
        self.source = source
        self.start()

    def run(self):
        try:
            from ultralytics import YOLO

            if self.model is None:
                self.model = YOLO(str(WEIGHT), task="detect")
                if tuple(self.model.names.values()) != CLASSES:
                    raise ValueError("预览权重的类别顺序错误")
            original = read_image(self.source)
            result = self.model.predict(original, imgsz=self.resolution, conf=.25,
                                        device="cpu", verbose=False)[0]
            details = [f"{self.model.names[int(cls)]} {conf:.0%}"
                       for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())]
            self.ready.emit(original, result.plot(), "  ·  ".join(details) or "当前阈值下未检测到目标")
        except Exception as error:
            logging.exception("离线预览推理失败")
            self.failed.emit(f"读取或推理失败：{error}")


class PreviewWindow(QWidget):
    def __init__(self, release):
        super().__init__()
        self.setWindowTitle("VisualSOP | 初版离线检测")
        self.resize(1170, 720)
        self.setMinimumSize(740, 460)
        self.setStyleSheet("""
            QWidget { background:#131c26; color:#e9f1f6; font:15px 'Microsoft YaHei UI'; }
            QLabel[role="title"] { font-size:24px; font-weight:700; }
            QLabel[role="status"] { color:#80e0ce; }
            QComboBox, QPushButton { background:#253f50; border:1px solid #3b5c6d; padding:8px; }
            QPushButton:hover { background:#31586b; }
            QLabel[role="view"] { background:#0b131b; border:1px solid #2d4455; }
        """)
        self.samples = sorted((ROOT / release["dataset"] / "images" / "test").glob("*.jpg"),
                              key=lambda path: ("running-eee-pc" not in path.name, path.name))
        self.worker = ImageInference(release["imgsz"])
        self.worker.ready.connect(self.show_result)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.enable_controls)
        self.images = ()

        main = QVBoxLayout(self)
        main.setContentsMargins(22, 17, 22, 17)
        title = QLabel("VisualSOP  初版离线检测")
        title.setProperty("role", "title")
        main.addWidget(title)
        metrics = release["metrics"]
        subtitle = QLabel(
            f"独立测试 {metrics['test']['images']} 张 · mAP50 {metrics['test']['map50']:.3f}"
            f"    |    置信度阈值 0.25    |    本地图片检测预览"
        )
        main.addWidget(subtitle)
        actions = QHBoxLayout()
        self.selection = QComboBox()
        for sample in self.samples:
            self.selection.addItem(sample.stem.rsplit("_", 1)[0], str(sample))
        self.selection.activated.connect(self.choose_sample)
        actions.addWidget(self.selection, 1)
        self.open_button = QPushButton("打开本地图片")
        self.open_button.clicked.connect(self.open_file)
        actions.addWidget(self.open_button)
        main.addLayout(actions)
        pair = QHBoxLayout()
        self.views = []
        for text in ("原始图片", "模型检测"):
            column = QVBoxLayout()
            column.addWidget(QLabel(text))
            label = QLabel("等待加载")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setProperty("role", "view")
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.views.append(label)
            column.addWidget(label, 1)
            pair.addLayout(column, 1)
        main.addLayout(pair, 1)
        self.status = QLabel("准备就绪")
        self.status.setProperty("role", "status")
        self.status.setWordWrap(True)
        main.addWidget(self.status)

    def choose_sample(self, index):
        if index >= 0:
            self.load_image(Path(self.selection.itemData(index)))

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "选图", str(ROOT / "Dataset"),
                                              "图片 (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path:
            self.load_image(Path(path))

    def load_image(self, source):
        if self.worker.isRunning():
            return
        self.status.setText(f"正在检测 {source.name}")
        self.open_button.setEnabled(False)
        self.selection.setEnabled(False)
        self.worker.predict(source)

    def enable_controls(self):
        self.open_button.setEnabled(True)
        self.selection.setEnabled(True)

    def show_result(self, original, annotated, result_text):
        self.images = tuple(self.to_pixmap(image) for image in (original, annotated))
        self.refresh_images()
        self.status.setText(result_text)

    def show_error(self, message):
        self.status.setText(message)

    @staticmethod
    def to_pixmap(image):
        height, width = image.shape[:2]
        frame = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888)
        return QPixmap.fromImage(frame)

    def refresh_images(self):
        for label, image in zip(self.views, self.images):
            label.setPixmap(image.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_images()

    def closeEvent(self, event):
        if self.worker.isRunning():
            self.status.setText("本次检测结束后可以关闭窗口")
            event.ignore()
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(filename=ROOT / "Logs" / "preview-v1-app.log", encoding="utf-8", level=logging.INFO)
    release = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not WEIGHT.is_file():
        raise FileNotFoundError(f"找不到已发布的预览模型 {WEIGHT}")
    app = QApplication(["VisualSOP Preview"])
    window = PreviewWindow(release)
    window.show()
    if args.self_check:
        window.worker.ready.connect(lambda *_: app.exit(0))
        window.worker.failed.connect(lambda _: app.exit(1))
    window.choose_sample(0)
    code = app.exec()
    window.worker.wait()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
