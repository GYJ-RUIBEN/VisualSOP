"""
文件名称：src/detector.py
文件作用：全图与局部 YOLO 推理及框融合
主要输入：BGR 帧、权重和配置
主要输出：原图坐标的五类框
依赖模块：Ultralytics、OpenCV
在整个项目中的位置：全图与局部 YOLO 推理及框融合
"""
from dataclasses import dataclass

import cv2

from tools.project import CLASSES, load_config, project_path


# 全图与局部 YOLO 推理及框融合
@dataclass(frozen=True)
class Detection:
    label: str
    box: tuple[float, float, float, float]
    confidence: float

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def overlap(a, b):
    """计算两个原图坐标框的交并比。"""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / total if total > 0 else 0.0


def active_weight(config=None, requested=None):
    """统一解析当前试验或已验收的 best.pt，拒绝命令行误用不同版本。"""
    settings = config if config is not None else load_config("Camera")
    path = project_path(settings["weight"])
    if path.name != "best.pt":
        raise ValueError("请在 Camera.yaml 中指定 YOLO26s 五类 best.pt")
    if requested and project_path(requested) != path:
        raise ValueError(f"指定权重与 Camera.yaml 不一致，当前使用 {path}")
    if not path.is_file():
        raise FileNotFoundError(f"缺少五类权重 {path}，请检查 Camera.yaml")
    return path


def load_yolo26s(path, *, pretrained=False):
    """核对网络结构与类别。官方 COCO 初始化权重仅在迁移训练时允许。"""
    from ultralytics import YOLO

    model = YOLO(str(path), task="detect")
    architecture = model.model.yaml
    # 读取模型本身的结构信息，避免依赖外部文件名判断规模。
    family = str(architecture.get("yaml_file", "")).lower()
    if model.task != "detect" or architecture.get("scale") != "s" or "yolo26" not in family:
        raise ValueError(f"{path} 的网络结构与 YOLO26s 检测模型不符")
    if not pretrained and model.names != dict(enumerate(CLASSES)):
        raise ValueError(f"{path} 类别顺序必须为 {CLASSES}")
    return model


class Detector:
    def __init__(self, config):
        # 每次启动只创建一个五类模型，整帧与可选局部裁切共用同一实例。
        self.path = active_weight(config)
        self.net = load_yolo26s(self.path)
        self.names = self.net.names
        self.config = config
        self.last_usb = None
        self.last_time = float("-inf")
        self.frames = 0

    def reset(self):
        self.last_usb = None
        self.last_time = float("-inf")
        self.frames = 0

    def predict(self, image):
        """所有图片和视频帧共用输入尺寸、阈值、设备和精度配置。"""
        return self.net.predict(image, imgsz=self.config["imgsz"], conf=self.config["confidence"],
                                iou=self.config.get("iou", .7), device=self.config["device"],
                                quantize=16 if self.config["fp16"] else None, verbose=False)[0]

    def _infer(self, image, x=0, y=0):
        result = self.predict(image)
        detections = []
        for left, top, right, bottom, confidence, cls in result.boxes.data[:, :6].cpu().tolist():
            label = self.names[int(cls)]
            if label in CLASSES:
                detections.append(Detection(label, (left + x, top + y, right + x, bottom + y), confidence))
        return detections

    def detect(self, frame, usb_stage, time):
        """仅在插接工序、USB 锚点有效且到达间隔时进行局部推理。"""
        self.frames += 1
        candidates = self._infer(frame)
        ports = [item for item in candidates if item.label == "usb_port"]
        laptops = [item for item in candidates if item.label == "laptop"]
        if len(ports) == 1 and len(laptops) == 1:
            x, y = ports[0].center
            laptop_x1, laptop_y1, laptop_x2, laptop_y2 = laptops[0].box
            padding = self.config["roi_padding_px"]
            if laptop_x1 - padding <= x <= laptop_x2 + padding and laptop_y1 - padding <= y <= laptop_y2 + padding:
                self.last_usb = (x, y)
                self.last_time = time
        if not (usb_stage and self.config["roi_enabled"] and self.last_usb is not None
                and time - self.last_time <= self.config["usb_history_seconds"]
                and self.frames % self.config["roi_interval"] == 0):
            return candidates
        x, y = self.last_usb
        radius = self.config["roi_padding_px"]
        left, right = max(0, int(x - radius)), min(frame.shape[1], int(x + radius))
        top, bottom = max(0, int(y - radius)), min(frame.shape[0], int(y + radius))
        if right <= left or bottom <= top:
            return candidates
        found = self._infer(frame[top:bottom, left:right], left, top)
        for item in found:
            if item.label not in {"usb_port", "receiver_free", "receiver_inserted"}:
                continue
            duplicate = next((i for i, existing in enumerate(candidates)
                              if item.label == existing.label and overlap(item.box, existing.box) > .40), None)
            if duplicate is None:
                candidates.append(item)
            elif item.confidence > candidates[duplicate].confidence:
                candidates[duplicate] = item
        return candidates


def draw_detections(image, detections):
    """画与原图同坐标的检测框及模型置信度。"""
    for detection in detections:
        left, top, right, bottom = map(round, detection.box)
        color = (235, 170, 30) if detection.label == "mouse" else (40, 215, 210)
        # 接口常贴近右边缘，文字向画面内收，避免缩放后类别被截断。
        text = f"{detection.label} {detection.confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(.55, image.shape[1] / 1750)
        thickness = max(1, round(2 * scale))
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        x = max(0, min(left, image.shape[1] - width - 4))
        y = max(height + 3, top - baseline - 3)
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness + 1)
        cv2.rectangle(image, (x, y - height - 3), (x + width + 4, y + baseline), (20, 25, 30), -1)
        cv2.putText(image, text, (x + 2, y), font, scale, color, thickness, cv2.LINE_AA)
    return image
