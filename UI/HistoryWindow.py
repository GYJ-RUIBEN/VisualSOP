"""
文件名称：UI/HistoryWindow.py
文件作用：查询 SQLite 证据并导出 CSV
主要输入：模拟产品编号及数据库
主要输出：逐工序照片、复检、测量及 CSV
依赖模块：PyQt6、csv、Database
在整个项目中的位置：质量追溯界面
"""
import csv
import re

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from Project import ROOT


class HistoryWindow(QDialog):
    columns = (("inspection_id", "任务"), ("step_code", "工序"), ("attempt_no", "尝试"),
               ("capture_point", "点位"), ("step_result", "工序状态"), ("final_result", "整轮"),
               ("mouse_x_mm", "实体 X"), ("cursor_x_px", "指针 X"), ("error_reason", "异常"),
               ("timestamp", "时间"))

    def __init__(self, db, parent=None, root=None):
        super().__init__(parent)
        self.db = db
        self.root = root or ROOT / "InspectionData"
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
        default = ROOT / "Results" / "inspection_history.csv"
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
