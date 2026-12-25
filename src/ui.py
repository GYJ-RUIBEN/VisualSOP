"""
文件名称：src/ui.py
文件作用：连接图像处理、SOP 和界面快照；验证并保存工位参数；查询 SQLite 证据并导出 CSV；显示实时图像、工序、曲线和结果
主要输入：工位配置、相机和操作指令
主要输出：工位画面、状态和追溯查询
依赖模块：PyQt6、检测、工序和数据库模块
在整个项目中的位置：显示实时图像、工序、曲线和结果
"""
import csv
import hashlib
import json
import logging
import re
import threading
import time
from queue import Empty, Full, Queue

import cv2
import numpy as np
import yaml
from PyQt6.QtCore import QPointF, QTimer, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.database import Database, Evidence
from src.detector import Detector
from src.inspection import STEPS, StateMachine, validate_inspection
from src.vision import Camera, gather
from tools.project import CLASSES, ROOT, load_config, project_path


# 连接图像处理、SOP 和界面快照
def deployment_approved(weight, digest, *, commissioning=False):
    """结论生成须由同一权重的五类测试记录和现场验收显式授权。"""
    approval = weight.with_suffix(".qualification.json")
    if not approval.is_file():
        return False
    try:
        record = json.loads(approval.read_text(encoding="utf-8"))
        coverage = record["test_instances"]
        return record["sha256"] == digest and (commissioning or record["site_accepted"] is True) and all(
            isinstance(coverage.get(label), int) and coverage[label] > 0 for label in CLASSES
        )
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return False


class Worker:
    def __init__(self, camera, station, inspection, database):
        self.camera_config = camera
        self.station = station
        self.inspection = inspection
        self.database = database
        self.commands = Queue(maxsize=16)
        self.output = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="VisualSOP-Inference", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _publish(self, event):
        """界面拥堵时保留最新快照，证据归档独立由 SOP 串行完成。"""
        try:
            self.output.put_nowait(event)
        except Full:
            try:
                self.output.get_nowait()
            except Empty:
                pass
            self.output.put_nowait(event)

    def _run(self):
        camera = Camera(self.camera_config)
        try:
            self._publish({"message": "正在加载模型和摄像头"})
            settings = self.camera_config.copy()
            detector = Detector(settings)
            model_path = detector.path
            qualified = self.station["calibration_confirmed"] \
                and self.camera_config.get("workflow_enabled", False)
            # 先导权重仅允许观察，不生成质检结论。
            qualified &= not any(part.startswith(("smoke_", "pilot_")) for part in model_path.parts)
            digest = hashlib.sha256()
            with model_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            hash_value = digest.hexdigest()
            model_id = model_path.name + "@" + hash_value[:12]
            commissioning = self.camera_config.get("commissioning_mode", False)
            qualified = qualified and deployment_approved(model_path, hash_value, commissioning=commissioning)
            evidence_root = None
            if commissioning and qualified:
                evidence_root = ROOT / "outputs" / "inspection" / "Commissioning"
                self.database = Database(evidence_root / "inspection.db")
            config_id = hashlib.sha256(json.dumps([settings, self.station, self.inspection], sort_keys=True).encode()
                                        ).hexdigest()[:12]
            evidence = Evidence(self.database, evidence_root) if qualified else None
            machine = StateMachine(self.inspection, self.station, evidence, model_id, config_id)
            camera.start()
            previous = None
            rate = 0.0
            ui_time = time.monotonic()
            counts_time = 0
            counts = {}
            while not self.stop_event.is_set():
                while True:
                    try:
                        action = self.commands.get_nowait()
                    except Empty:
                        break
                    if action == "calibrate":
                        detector.reset()
                    try:
                        machine.command(action)
                    except Exception as error:
                        logging.exception("操作失败")
                        machine.message = f"操作失败：{error}"
                        machine.pause = True
                try:
                    timestamp, captured_at, frame = camera.frames.get(timeout=.20)
                except Empty:
                    if camera.error:
                        if machine.step == 5 and machine.last:
                            # 保存最后一张实际帧，记录后续画面丢失的原因。
                            machine._finish("REVIEW", camera.error, machine.last)
                        self._publish({"message": camera.error, "error": True})
                        break
                    continue
                detections = detector.detect(frame, machine.step in (2, 3, 8), timestamp)
                obs = gather(frame, detections, timestamp, self.station, captured_at, preview=machine.preview)
                now = time.monotonic()
                if previous is not None and now > previous:
                    current = 1 / (now - previous)
                    rate = current if not rate else .9 * rate + .1 * current
                previous = now
                machine.process(obs)
                if len(machine.motion_path) > 1:
                    path = np.rint(machine.motion_path).astype(np.int32)
                    cv2.polylines(obs.annotated, [path], False, (120, 215, 230), 2)
                if now - ui_time < .08:
                    continue
                if now - counts_time >= 1.0:
                    counts = self.database.stats()
                    counts_time = now
                event = dict(frame=obs.annotated, fps=rate, counts=counts, model_id=model_id,
                             step=machine.step, commissioning=commissioning and qualified,
                             preview=machine.preview, targets=obs.target_count,
                             evidence_root=evidence_root, database=self.database,
                             completed=tuple(machine.completed), product=machine.product,
                             fit=machine.fit, result=machine.result, message=machine.message,
                             paused=machine.pause, locked=machine.result is not None,
                             samples=tuple(machine.sample_rows), has_task=machine.inspection is not None,
                             error=machine.storage_error)
                self._publish(event)
                ui_time = now
        except Exception as error:
            logging.exception("视觉线程异常")
            self._publish({"message": f"视觉线程异常：{error}", "error": True})
        finally:
            if camera.thread.ident is not None:
                camera.stop()


# 验证并保存工位参数
def validate_station(camera, station):
    """检查摄像头、分辨率、物理尺寸和 HSV 阈值。"""
    for key in ("width", "height", "fps", "imgsz", "roi_interval", "roi_padding_px"):
        if type(camera[key]) is not int or camera[key] <= 0:
            raise ValueError(f"摄像头参数 {key} 必须是正整数")
    if type(camera["index"]) is not int or camera["index"] < 0 or not 0 < camera["confidence"] <= 1:
        raise ValueError("摄像头编号或置信度无效")
    if "iou" in camera and (type(camera["iou"]) not in (int, float) or not 0 < camera["iou"] <= 1):
        raise ValueError("NMS IoU 阈值必须在 0 到 1 之间")
    if not isinstance(camera["weight"], str) or not camera["weight"].strip():
        raise ValueError("请输入有效权重路径")
    for key in ("roi_width_mm", "roi_height_mm", "screen_width_px", "screen_height_px", "marker_inset_px"):
        if not np.isfinite(station[key]) or station[key] <= 0:
            raise ValueError(f"标定参数 {key} 必须是有限正数")
    if min(station["screen_width_px"], station["screen_height_px"]) < 4 * station["marker_inset_px"]:
        raise ValueError("屏幕定位点边距过大")
    for key in ("marker_neighborhood_fraction", "marker_min_area_fraction", "duplicate_laptop_iou"):
        if not 0 < station[key] <= 1:
            raise ValueError(f"{key} 必须大于 0 且不超过 1")
    if not 0 <= station["marker_min_contrast"] <= 255:
        raise ValueError("定位点亮度差必须在 0 到 255 之间")
    for color in ("blue", "green", "magenta"):
        lower, upper = station[f"{color}_lower"], station[f"{color}_upper"]
        if len(lower) != 3 or len(upper) != 3 or any(
            type(a) is not int or type(b) is not int or not 0 <= a <= b <= maximum
            for a, b, maximum in zip(lower, upper, (179, 255, 255))
        ):
            raise ValueError(f"{color} HSV 范围无效")


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("工位与检测参数")
        self.resize(730, 620)
        self.editors = {}
        layout = QVBoxLayout(self)
        explanation = QLabel("修改后保存。重新启动摄像头才能应用新参数。完成工位标定和权重验收后再启用质检。")
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        tabs = QTabWidget()
        for name, label in (("Camera", "摄像头与模型"), ("Station", "工位标定"), ("Inspection", "检测规则")):
            path = ROOT / "configs" / f"{name}.yaml"
            editor = QPlainTextEdit(path.read_text(encoding="utf-8"))
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            self.editors[name] = (path, editor)
            tabs.addTab(editor, label)
        layout.addWidget(tabs)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self):
        try:
            texts = {name: editor.toPlainText() for name, (_, editor) in self.editors.items()}
            configs = {name: yaml.safe_load(value) for name, value in texts.items()}
            validate_station(configs["Camera"], configs["Station"])
            validate_inspection(configs["Inspection"])
            for name, (path, _) in self.editors.items():
                # 内容未改变时保留时间戳和文件。
                if path.read_text(encoding="utf-8") == texts[name]:
                    continue
                temporary = path.with_suffix(".yaml.tmp")
                temporary.write_text(texts[name], encoding="utf-8")
                temporary.replace(path)
        except (TypeError, KeyError, OSError, ValueError, yaml.YAMLError) as error:
            QMessageBox.warning(self, "参数保存失败", str(error))
            return
        self.accept()


# 查询 SQLite 证据并导出 CSV
class HistoryWindow(QDialog):
    columns = (("inspection_id", "任务"), ("step_code", "工序"), ("attempt_no", "尝试"),
               ("capture_point", "点位"), ("step_result", "工序状态"), ("final_result", "整轮"),
               ("mouse_x_mm", "实体 X"), ("cursor_x_px", "指针 X"), ("error_reason", "异常"),
               ("timestamp", "时间"))

    def __init__(self, db, parent=None, root=None):
        super().__init__(parent)
        self.db = db
        self.root = root or ROOT / "outputs" / "inspection"
        self.data = []
        self.setWindowTitle("质量追溯")
        self.resize(1080, 735)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.field = QLineEdit()
        self.field.setPlaceholderText("例如 MOUSE-000001")
        self.field.returnPressed.connect(self.search)
        toolbar.addWidget(self.field)
        for text, handler in (("查询", self.search), ("导出 CSV", self.export)):
            button = QPushButton(text)
            button.clicked.connect(handler)
            toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels([label for _, label in self.columns])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.currentCellChanged.connect(self.show_record)
        layout.addWidget(self.table, 2)
        images = QHBoxLayout()
        self.original = QLabel("原始照片")
        self.annotated = QLabel("标注照片")
        for label in (self.original, self.annotated):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(260, 180)
            images.addWidget(label)
        layout.addLayout(images)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)

    def search(self):
        match = re.fullmatch(r"(?:MOUSE-)?([0-9]{1,12})", self.field.text().strip().upper())
        if not match:
            self.details.setText("请输入有效产品编号")
            return
        try:
            self.data = self.db.history(int(match[1]))
        except Exception as error:
            self.details.setText(f"查询失败：{error}")
            return
        self.table.setRowCount(len(self.data))
        for row, values in enumerate(self.data):
            for column, (key, _) in enumerate(self.columns):
                value = values[key]
                if key == "inspection_id":
                    value = f"TEST-{value:06d}"
                elif isinstance(value, float):
                    value = f"{value:.2f}"
                self.table.setItem(row, column, QTableWidgetItem(str(value) if value is not None else "—"))
        self.table.resizeColumnsToContents()
        if self.data:
            self.table.selectRow(0)
            self.show_record(0)
        else:
            self.show_record(-1)

    def show_record(self, row, *_):
        self.original.setText("原始照片")
        self.annotated.setText("标注照片")
        if not 0 <= row < len(self.data):
            self.details.setText("未找到工序记录")
            return
        item = self.data[row]
        for label, key in [(self.original, "original_image_path"), (self.annotated, "annotated_image_path")]:
            if item[key]:
                path = (self.root / item[key]).resolve()
                if path.is_relative_to(self.root / "Products"):
                    picture = QPixmap(str(path))
                    if not picture.isNull():
                        label.setPixmap(picture.scaled(475, 250, Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation))
        self.details.setText(f"标准 DPI {item['target_dpi']} · 等效 DPI {item['measured_dpi']} · "
                             f"偏差 {item['error_percent']}\n"
                             f"采点数据 {item['capture_data'] or '—'}\n工序数据 {item['measurement_data'] or '—'}"
                             f"\n拟合数据 {item['fit_data'] or '—'}")

    def export(self):
        if not self.data:
            return
        default = ROOT / "outputs" / "inspection_history.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "导出质量记录", str(default), "CSV (*.csv)")
        if not filename:
            return
        try:
            with open(filename, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.data[0]))
                writer.writeheader()
                writer.writerows(self.data)
        except OSError as error:
            QMessageBox.warning(self, "导出失败", str(error))


# 显示实时图像、工序、曲线和结果
STYLE = """
QWidget { background: #111820; color: #dce6ee; font-family: "Microsoft YaHei UI"; font-size: 13px; }
QLabel[role="title"] { color: #f5faff; font-size: 22px; font-weight: 700; }
QLabel[role="metric"] { color: #8ce8d7; font-size: 18px; font-weight: 700; }
QLabel[role="muted"] { color: #96aabb; }
QLabel[role="message"] { background: #182631; padding: 10px; color: #d9edf7; }
QLabel[role="error"] { background: #3b2326; padding: 10px; color: #ffbbae; }
QLabel[phase="done"] { color: #8ce8d7; }
QLabel[phase="active"] { color: #111820; background: #a5e5ef; font-weight: 700; }
QLabel[phase="review"] { color: #ffd79a; background: #423023; }
QLabel[phase="error"] { color: #ffc7bc; background: #4b2929; }
QFrame[role="panel"] { background: #15202a; border: 1px solid #2c4051; border-radius: 6px; }
QPushButton { background: #233749; padding: 7px 10px; border: 1px solid #3a5265; border-radius: 4px; }
QPushButton:hover { background: #315168; }
QPushButton:disabled { color: #617080; background: #17232d; }
QPushButton[role="primary"] { background: #77d5c6; color: #101e24; font-weight: 700; }
QLineEdit,QTableWidget,QPlainTextEdit { background: #17232c; border: 1px solid #324655; padding: 4px; }
QHeaderView::section { background: #26394a; padding: 5px; color: #dae7ed; }
QTabBar::tab { background: #273b4c; padding: 8px; }
QTabBar::tab:selected { background: #3c586b; }
"""


class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.samples = ()
        self.setMinimumHeight(132)

    def set_samples(self, rows):
        if rows != self.samples:
            self.samples = rows
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, top, right, bottom = 40, 20, self.width() - 12, self.height() - 28
        painter.setPen(QColor("#557082"))
        painter.drawLine(left, bottom, right, bottom)
        painter.drawLine(left, bottom, left, top)
        painter.drawText(3, top + 4, "px")
        painter.drawText(right - 24, bottom + 20, "mm")
        painter.setPen(QColor("#81e1d0"))
        painter.drawText(left + 8, 14, "实测")
        painter.setPen(QColor("#f2bf72"))
        painter.drawText(left + 60, 14, "理论")
        xscale = max([1.0, *(row["actual_mm"] for row in self.samples)])
        yscale = max([1.0, *(max(row["actual_displacement"], row["expected_displacement"]) for row in self.samples)])
        for key, color in [("expected_displacement", "#f2bf72"), ("actual_displacement", "#81e1d0")]:
            painter.setPen(QPen(QColor(color), 2))
            previous = None
            for row in self.samples:
                point = QPointF(left + row["actual_mm"] / xscale * (right - left),
                                bottom - row[key] / yscale * (bottom - top))
                if previous:
                    painter.drawLine(previous, point)
                painter.drawEllipse(point, 3, 3)
                previous = point


class MainWindow(QMainWindow):
    def __init__(self, database):
        super().__init__()
        self.db = database
        self.history_db = database
        self.history_root = None
        self.worker = None
        self.setWindowTitle("VisualSOP · 工业视觉质检")
        self.resize(1360, 850)
        self.setMinimumSize(950, 650)
        self.setStyleSheet(STYLE)
        outer = QWidget()
        self.setCentralWidget(outer)
        layout = QVBoxLayout(outer)
        layout.setContentsMargins(20, 15, 20, 15)
        header = QHBoxLayout()
        title = QLabel("VisualSOP  工业视觉质检")
        title.setProperty("role", "title")
        header.addWidget(title)
        header.addStretch()
        self.start_button = self._button("启动摄像头", self.toggle_camera, primary=True)
        self.settings_button = self._button("参数设置", self.settings)
        header.addWidget(self.start_button)
        header.addWidget(self.settings_button)
        header.addWidget(self._button("历史追溯", self.history))
        layout.addLayout(header)

        split = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(split, 1)
        left = QFrame()
        left.setProperty("role", "panel")
        view = QVBoxLayout(left)
        video_head = QHBoxLayout()
        video_head.addWidget(QLabel("实时工位"))
        video_head.addStretch()
        self.camera_status = QLabel("摄像头未启动")
        self.camera_status.setProperty("role", "muted")
        video_head.addWidget(self.camera_status)
        view.addLayout(video_head)
        self.video = QLabel("启动摄像头后显示实时画面")
        self.video.setMinimumSize(540, 320)
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setStyleSheet("QLabel {background:#0b1117;color:#9ab0c1;}")
        view.addWidget(self.video, 1)
        self.notice = QLabel("等待启动")
        self.notice.setProperty("role", "message")
        self.notice.setWordWrap(True)
        view.insertWidget(1, self.notice)
        split.addWidget(left)

        right = QFrame()
        right.setProperty("role", "panel")
        side = QVBoxLayout(right)
        side.addWidget(QLabel("工序进度"))
        self.steps = []
        for code, name in enumerate(STEPS):
            label = QLabel(f"S{code:02d}   {name}   等待")
            label.setContentsMargins(7, 3, 3, 3)
            side.addWidget(label)
            self.steps.append(label)
        side.addWidget(QLabel("性能测量"))
        self.measurement = QLabel("等效 DPI —")
        self.measurement.setProperty("role", "metric")
        self.measurement.setWordWrap(True)
        side.addWidget(self.measurement)
        self.details = QLabel("等待有效采样")
        self.details.setWordWrap(True)
        side.addWidget(self.details)
        self.chart = Chart()
        side.addWidget(self.chart)
        self.batch = QLabel("批次统计")
        self.batch.setWordWrap(True)
        side.addWidget(self.batch)
        side.addStretch(1)
        split.addWidget(right)
        split.setSizes([910, 400])

        controls = QGridLayout()
        self.actions = {}
        for index, (action, text) in enumerate((
            ("pause", "暂停检测"), ("resume", "恢复检测"), ("retry", "重新检测"),
            ("calibrate", "重新标定"), ("review", "人工复检"), ("manual_ng", "人工确认不合格"),
        )):
            button = self._button(text, lambda checked=False, key=action: self.action(key))
            button.setEnabled(False)
            self.actions[action] = button
            controls.addWidget(button, 0, index)
        layout.addLayout(controls)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(80)
        self.has_task = False
        self.update_counts(self.db.stats())

    def _button(self, caption, callback, primary=False):
        button = QPushButton(caption)
        button.clicked.connect(callback)
        if primary:
            button.setProperty("role", "primary")
        return button

    def update_counts(self, counts):
        passed, failed, review = (counts.get(key, 0) for key in ("PASS", "NG", "REVIEW"))
        rate = f"{passed / (passed + failed):.1%}" if passed + failed else "—"
        self.batch.setText(f"已完成 {passed+failed+review}    合格 {passed}    异常 {failed}    "
                           f"待复检 {review}\n合格率 {rate}")

    def message(self, text, error=False):
        self.notice.setText(text)
        self.notice.setProperty("role", "error" if error else "message")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)

    def toggle_camera(self):
        if self.worker and self.worker.thread.is_alive():
            self.worker.stop()
            self.message("正在停止检测线程")
            return
        try:
            camera, station, inspection = (load_config(name) for name in ("Camera", "Station", "Inspection"))
            validate_station(camera, station)
            self.target = inspection["target_dpi"]
            self.worker = Worker(camera, station, inspection, self.db)
            self.worker.start()
        except Exception as error:
            self.message(str(error), True)
            return
        self.start_button.setText("停止摄像头")
        self.settings_button.setEnabled(False)
        self.message("正在启动摄像头")

    def refresh(self):
        if not self.worker:
            return
        try:
            state = self.worker.output.get_nowait()
        except Empty:
            if not self.worker.thread.is_alive():
                self.start_button.setText("启动摄像头")
                self.settings_button.setEnabled(True)
                for button in self.actions.values():
                    button.setEnabled(False)
                self.camera_status.setText("摄像头已停止")
                self.camera_status.setToolTip("")
                self.video.setText("摄像头已停止，点击启动摄像头重新采集")
                if self.notice.property("role") != "error":
                    self.message("检测已停止")
                for index, label in enumerate(self.steps):
                    label.setText(f"S{index:02d}   {STEPS[index]}   未运行")
                    label.setProperty("phase", "waiting")
                    label.style().unpolish(label)
                    label.style().polish(label)
                self.worker = None
            return
        prefix = "试运行 · " if state.get("commissioning") else ""
        if state.get("preview"):
            prefix = f"先导预览 · S{state['step']:02d} · "
        self.message(prefix + state["message"], state.get("error", False))
        self.history_db = state.get("database", self.db)
        self.history_root = state.get("evidence_root")
        if "frame" not in state:
            if state.get("error"):
                self.video.setText("画面不可用")
            return
        frame = state["frame"]
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        preview = QPixmap.fromImage(image).scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.FastTransformation)
        self.video.setPixmap(preview)
        self.camera_status.setText(f"{width} × {height}    {state['fps']:.1f} FPS    {state['targets']} 个目标")
        self.camera_status.setToolTip(state["model_id"])
        self.has_task = state.get("has_task", False)
        step, finished = state.get("step"), state.get("completed", ())
        for index, widget in enumerate(self.steps):
            phase, title = "waiting", "等待"
            if index in finished:
                phase, title = "done", "完成"
            if state.get("preview") and index >= 2:
                title = "未启用"
            if index == step and index not in finished:
                phase, title = "active", "执行中"
                if state.get("paused") or state.get("result") == "REVIEW":
                    phase, title = "review", "待复检"
                if state.get("error"):
                    phase, title = "error", "异常"
            widget.setText(f"S{index:02d}   {STEPS[index]}   {title}")
            widget.setProperty("phase", phase)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        for key, button in self.actions.items():
            permitted = not state.get("preview") or key in ("pause", "resume", "calibrate")
            if key in ("manual_ng", "review"):
                permitted = permitted and self.has_task and not state.get("locked")
            button.setEnabled(permitted)
        rows = state.get("samples", ())
        fit = state.get("fit") or {}
        product = state.get("product")
        product_label = f"MOUSE-{product:06d}" if product else "等待产品"
        dpi_label = f"{fit['dpi']:.1f}" if fit else "—"
        self.measurement.setText(f"{state.get('result') or '待测'}    等效 DPI {dpi_label}\n"
                                 f"{product_label} · 标准 DPI {self.target}")
        if rows:
            latest = rows[-1]
            error = f"{fit['error_percent']:.2f}%" if fit else "—"
            self.details.setText(f"P{len(rows)-1:02d} · 有效点 {len(rows)} · {latest['elapsed_seconds']:.1f} 秒\n"
                                 f"鼠标 {latest['actual_mm']:.2f} mm · 指针 {latest['actual_displacement']:.1f} px\n"
                                 f"理论 {latest['expected_displacement']:.1f} px · 偏差 {error}")
        else:
            self.details.setText("等待有效采样")
        self.chart.set_samples(rows)
        self.update_counts(state["counts"])

    def settings(self):
        SettingsDialog(self).exec()

    def history(self):
        HistoryWindow(self.history_db, self, self.history_root).exec()

    def action(self, key):
        if not self.worker:
            return
        if key == "manual_ng" and QMessageBox.question(
            self, "人工确认不合格", "是否将当前检测任务锁定为人工 NG？"
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.worker.commands.put_nowait(key)
        except Full:
            self.message("操作等待队列已满，请稍后重试", True)

    def closeEvent(self, event):
        if self.worker and self.worker.thread.is_alive():
            self.worker.stop()
            event.ignore()
            QTimer.singleShot(300, self.close)
        else:
            event.accept()
