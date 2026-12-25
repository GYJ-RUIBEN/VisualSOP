"""
文件名称：Vision/Detector.py
文件作用：全图与局部 YOLO 推理及框融合
主要输入：BGR 帧、模型权重、工序上下文
主要输出：原图坐标的五类检测框及置信度
依赖模块：Ultralytics、OpenCV、Project
在整个项目中的位置：视觉检测
"""
from dataclasses import dataclass



import cv2

from Project import CLASSES, project_path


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


class Detector:
    def __init__(self, config, require_five=True):
        from ultralytics import YOLO

        path = project_path(config["weight"])
        if not path.is_file():
            raise FileNotFoundError(f"未找到模型权重 {path}")
        self.net = YOLO(str(path), task="detect")
        self.names = self.net.names
        self.five_classes = tuple(self.names.values()) == CLASSES
        if require_five and not self.five_classes:
            # COCO 等模型不含 receiver_free、usb_port、receiver_inserted，工位无法据此出结论。
            raise ValueError(
                f"权重 {path.name} 的类别不是项目五类而是 {len(self.names)} 类，"
                f"缺少或错位：{tuple(self.names.values())[:5]}"
            )
        self.config = config
        self.last_usb = None
        self.last_time = float("-inf")
        self.frames = 0

    def reset(self):
        self.last_usb = None
        self.last_time = float("-inf")
        self.frames = 0

    def _infer(self, image, x=0, y=0):
        result = self.net.predict(image, imgsz=self.config["imgsz"], conf=self.config["confidence"],
                                  iou=self.config.get("iou", .7),
                                  device=self.config["device"], half=self.config["fp16"], verbose=False)[0]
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
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        cv2.putText(image, f"{detection.label} {detection.confidence:.2f}", (left, max(14, top - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return image
