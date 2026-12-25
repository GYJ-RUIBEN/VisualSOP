"""
文件名称：Vision/SpatialRelation.py
文件作用：提取同一帧的空间关系
主要输入：BGR 帧、检测框及采集时刻
主要输出：原图、叠加图和状态机观测
依赖模块：OpenCV、NumPy、Vision 子模块
在整个项目中的位置：视觉与 SOP 连接
"""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from Vision.BlueROI import blue_corners, mouse_inside
from Vision.Detector import draw_detections
from Vision.GreenPointer import green_position, screen_corners


@dataclass(frozen=True)
class Observation:
    time: float
    frame: np.ndarray
    annotated: np.ndarray
    blue: np.ndarray | None
    screen: np.ndarray | None
    cursor: tuple | None
    mouse: tuple | None
    mouse_visible: bool
    mouse_confidence: float | None
    usb_port: tuple | None
    free: tuple | None
    inserted: tuple | None
    inserted_confidence: float | None
    station_visible: bool
    ambiguous_receivers: bool = False
    captured_at: str | None = None


def gather(frame, detections, time, config, captured_at=None):
    """鼠标框投影参考点取下边中点。插接状态仍需结合稳定的接口锚点。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = blue_corners(hsv, config)
    screen = screen_corners(hsv, config)
    cursor = green_position(hsv, screen, config) if screen is not None else None
    targets = {}
    for label in ("laptop", "mouse", "usb_port", "receiver_free", "receiver_inserted"):
        matches = [item for item in detections if item.label == label]
        targets[label] = matches[0] if len(matches) == 1 else None
    mouse = targets["mouse"]
    box_center = None
    if mouse and blue is not None and mouse_inside(mouse.box, blue, config["blue_edge_margin_px"]):
        left, _, right, bottom = mouse.box
        box_center = ((left + right) / 2, bottom)
    laptop = targets["laptop"]
    port = targets["usb_port"]
    port_center = None
    if laptop and port:
        x, y = port.center
        left, top, right, bottom = laptop.box
        tolerance = config["usb_anchor_tolerance_px"]
        if left - tolerance <= x <= right + tolerance and top - tolerance <= y <= bottom + tolerance:
            port_center = port.center
    free, inserted = targets["receiver_free"], targets["receiver_inserted"]
    # 保存原始帧以外另生成叠加图，数据库和测量始终使用同一帧。
    annotated = draw_detections(frame.copy(), detections)
    for quad, color in [(blue, (250, 150, 25)), (screen, (230, 50, 220))]:
        if quad is not None:
            cv2.polylines(annotated, [quad.astype(np.int32)], True, color, 2)
    if cursor:
        cv2.circle(annotated, tuple(map(round, cursor)), 7, (60, 240, 40), 2)
    if box_center:
        cv2.circle(annotated, tuple(map(round, box_center)), 5, (230, 160, 50), -1)
    return Observation(time, frame, annotated, blue, screen, cursor, box_center,
                       any(item.label == "mouse" for item in detections), mouse.confidence if mouse else None,
                       port_center, free.center if free else None, inserted.center if inserted else None,
                       inserted.confidence if inserted else None, laptop is not None,
                       any(sum(item.label == state for item in detections) > 1
                           for state in ("receiver_free", "receiver_inserted")), captured_at)


def close_to(first, second, tolerance):
    """仅当两个点均存在且空间距离合理时返回确认。"""
    return first is not None and second is not None and hypot(first[0] - second[0], first[1] - second[1]) <= tolerance
