"""
文件名称：UI/MainWindow.py
文件作用：显示实时图像、工序、曲线和结果
主要输入：工作线程快照、配置和人工操作
主要输出：工作台界面及线程命令
依赖模块：PyQt6、UI.Worker、Database
在整个项目中的位置：桌面交互
"""
from queue import Empty, Full

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                             QPushButton, QSplitter, QVBoxLayout, QWidget)

from Project import load_config
from SOP.StateMachine import STEPS
from UI.HistoryWindow import HistoryWindow
from UI.Settings import SettingsDialog, validate_station
from UI.Worker import Worker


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
        view.addWidget(self.notice)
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
            return
        prefix = "试运行 · " if state.get("commissioning") else ""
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
        self.camera_status.setText(f"{width} × {height}    {state['fps']:.1f} FPS")
        self.camera_status.setToolTip(state["model_id"])
        self.has_task = state.get("has_task", False)
        step, finished = state.get("step"), state.get("completed", ())
        for index, widget in enumerate(self.steps):
            phase, title = "waiting", "等待"
            if index in finished:
                phase, title = "done", "完成"
            if index == step:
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
            permitted = step is not None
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
