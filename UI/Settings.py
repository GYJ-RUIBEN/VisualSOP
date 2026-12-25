"""
文件名称：UI/Settings.py
文件作用：验证并保存工位参数
主要输入：用户修改的 Camera、Station、Inspection YAML
主要输出：已验证的本地 YAML 配置
依赖模块：PyQt6、PyYAML、NumPy
在整个项目中的位置：桌面交互
"""



import numpy as np
import yaml
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QMessageBox, QPlainTextEdit,
                             QTabWidget, QVBoxLayout)

from Project import ROOT
from SOP.StateMachine import validate_inspection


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
            path = ROOT / "Config" / f"{name}.yaml"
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
