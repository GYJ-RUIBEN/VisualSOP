"""
文件名称：src/vision.py
文件作用：采集摄像头并保留最新有效帧；计算桌面与屏幕独立透视映射；识别蓝色胶带内边界和位置关系；识别屏幕标记及屏幕指针；提取同一帧的空间关系
主要输入：摄像头画面和检测框
主要输出：标定坐标及同帧观测
依赖模块：OpenCV、NumPy、detector
在整个项目中的位置：提取同一帧的空间关系
"""
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from math import hypot
from queue import Empty, Full, Queue

import cv2
import numpy as np

from src.detector import draw_detections, overlap


# 采集摄像头并保留最新有效帧
class Camera:
    def __init__(self, settings):
        self.settings = settings
        self.frames = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.error = None
        self.started = threading.Event()
        self.thread = threading.Thread(target=self._read, name="VisualSOP-Camera", daemon=True)

    def _read(self):
        camera = None
        try:
            camera = cv2.VideoCapture(self.settings["index"], cv2.CAP_DSHOW)
            if not camera.isOpened():
                camera.release()
                camera = cv2.VideoCapture(self.settings["index"], cv2.CAP_MSMF)
            if not camera.isOpened():
                self.error = "摄像头无法打开。检查设备编号和 Windows 相机权限。"
                return
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings["width"])
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings["height"])
            camera.set(cv2.CAP_PROP_FPS, self.settings["fps"])
            self.started.set()
            last_good = time.monotonic()
            while not self.stop_event.is_set():
                success, frame = camera.read()
                now = time.monotonic()
                if not success:
                    if now - last_good > 2.0:
                        self.error = "摄像头画面持续丢失，当前测量暂停"
                        break
                    self.stop_event.wait(.03)
                    continue
                last_good = now
                captured_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                try:
                    self.frames.put_nowait((now, captured_at, frame))
                except Full:
                    try:
                        self.frames.get_nowait()
                    except Empty:
                        pass
                    self.frames.put_nowait((now, captured_at, frame))
        except Exception as error:
            self.error = f"摄像头异常：{error}"
        finally:
            self.started.set()
            if camera is not None:
                camera.release()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.5)


# 计算桌面与屏幕独立透视映射
def ordered_quad(points):
    """按左上、右上、右下、左下排列工位点，拒绝非凸和退化四边形。"""
    points = np.asarray(points, np.float32).reshape(4, 2)
    if not np.isfinite(points).all():
        raise ValueError("角点含无效坐标")
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    corners = points[np.argsort(angle)]
    start = int(np.argmin(corners.sum(axis=1)))
    corners = np.roll(corners, -start, axis=0)
    # 工位构图应保持桌面和屏幕上边缘大致水平，避免角点被旋转误认。
    upper = corners[1] - corners[0]
    lower = corners[2] - corners[3]
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 36 \
            or min(upper[0], lower[0]) <= 0 \
            or abs(upper[1]) >= upper[0] or abs(lower[1]) >= lower[0]:
        raise ValueError("四角排序、面积或工位朝向不可靠")
    return corners


@dataclass(frozen=True)
class Plane:
    corners: np.ndarray
    matrix: np.ndarray

    def to_plane(self, point):
        """把实拍图坐标转换到当前平面坐标。"""
        data = np.asarray(point, np.float32).reshape(1, 1, 2)
        # 对单个点检查齐次除数，避免退化被误读为原点。
        divisor = self.matrix[2] @ np.array([*data.ravel(), 1.0])
        if not np.isfinite(data).all() or abs(divisor) < 1e-8:
            raise ValueError("点无法投影")
        result = cv2.perspectiveTransform(data, self.matrix).reshape(2)
        if not np.isfinite(result).all():
            raise ValueError("投影坐标无效")
        return float(result[0]), float(result[1])


def make_plane(corners, width, height, inset=0):
    """在桌面映射到真实边长，屏幕映射到四个定位点的真实像素位置。"""
    if not np.isfinite([width, height, inset]).all() or inset < 0 or min(width, height) <= 2 * inset:
        raise ValueError("标定宽高或边距无效")
    corners = ordered_quad(corners)
    reference = np.array([
        [inset, inset], [width - inset, inset], [width - inset, height - inset], [inset, height - inset],
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners, reference)
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("透视变换退化")
    return Plane(corners, matrix)


def same_geometry(reference, observed, tolerance):
    """以最大角点位移判断镜头或标记是否发生足以影响测量的移动。"""
    return observed is not None and np.linalg.norm(reference - observed, axis=1).max() <= tolerance


# 识别蓝色胶带内边界和位置关系
def blue_corners(hsv, config):
    """蓝胶带环的孔对应实际内边界。多个候选或框触边时要求重新调整。"""
    mask = cv2.inRange(hsv, np.array(config["blue_lower"]), np.array(config["blue_upper"]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    height, width = hsv.shape[:2]
    candidates = []
    for contour, relation in zip(contours, hierarchy[0]):
        parent = relation[3]
        area = cv2.contourArea(contour)
        if parent < 0 or area < width * height * config["station_min_fraction"]:
            continue
        bounds = cv2.boundingRect(contours[parent])
        x, y, w, h = bounds
        if min(x, y) < 1 or x + w >= width or y + h >= height:
            continue
        vertices = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(vertices) != 4 or not cv2.isContourConvex(vertices):
            continue
        if cv2.contourArea(vertices) < 0.90 * area:
            continue
        try:
            candidates.append(ordered_quad(vertices))
        except ValueError:
            continue
    return candidates[0] if len(candidates) == 1 else None


def mouse_inside(box, corners, margin):
    """检测框四角都要达到内框安全边距。"""
    left, top, right, bottom = box
    return all(cv2.pointPolygonTest(corners, point, True) >= margin for point in
               [(left, top), (right, top), (right, bottom), (left, bottom)])


# 识别屏幕标记及屏幕指针
def components(mask, minimum, maximum):
    """输出面积合格的连通域中心，保留最小形状约束排除长条反光。"""
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [
        tuple(map(float, centers[i])) for i in range(1, count)
        if minimum <= stats[i, cv2.CC_STAT_AREA] <= maximum
        and min(stats[i, 2], stats[i, 3]) >= 2
        and max(stats[i, 2], stats[i, 3]) <= 2.5 * min(stats[i, 2], stats[i, 3])
    ]


def screen_corners(hsv, config):
    """使用 PointerTest 的四个品红标记估计屏幕平面。"""
    mask = cv2.inRange(hsv, np.array(config["magenta_lower"]), np.array(config["magenta_upper"]))
    height, width = mask.shape
    minimum = max(6, int(width * height * config["marker_min_area_fraction"]))
    candidates = components(mask, minimum, max(100, height * width // 400))
    # 屏幕四角在斜视时亮度差异较大，用各自邻域的亮度中位数作基准。
    radius = max(6, round(width * config["marker_neighborhood_fraction"]))
    points = []
    for cx, cy in candidates:
        x, y = round(cx), round(cy)
        patch = hsv[max(0, y-radius):y+radius, max(0, x-radius):x+radius, 2]
        if float(hsv[y, x, 2]) - np.median(patch) >= config["marker_min_contrast"]:
            points.append((cx, cy))
    if len(points) != 4:
        return None
    try:
        quad = ordered_quad(points)
        if cv2.contourArea(quad) >= hsv.shape[0] * hsv.shape[1] * config["screen_min_fraction"]:
            return quad
    except ValueError:
        pass
    return None


def green_position(hsv, screen, config):
    """只在定位标记围成的屏幕内部接受唯一绿色圆点。"""
    mask = cv2.inRange(hsv, np.array(config["green_lower"]), np.array(config["green_upper"]))
    region = np.zeros(hsv.shape[:2], np.uint8)
    cv2.fillConvexPoly(region, np.rint(screen).astype(np.int32), 255)
    points = components(cv2.bitwise_and(mask, region), config["pointer_min_area_px"], config["pointer_max_area_px"])
    return points[0] if len(points) == 1 else None


# 提取同一帧的空间关系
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
    mouse_outside: bool = False
    target_count: int = 0


def select_laptop(detections, screen, threshold):
    """同一屏幕被重复框住时，优先取包含四个标记的最紧框。独立电脑仍保留。"""
    laptops = [item for item in detections if item.label == "laptop"]
    if screen is None or len(laptops) < 2:
        return detections
    enclosing = []
    for item in laptops:
        x1, y1, x2, y2 = item.box
        if all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in screen):
            enclosing.append(item)
    if len(enclosing) < 2:
        return detections
    best = min(enclosing, key=lambda d: (d.box[2]-d.box[0]) * (d.box[3]-d.box[1]))
    return [d for d in detections if d is best or d not in enclosing or overlap(best.box, d.box) < threshold]


def outside_station(mouse, blue, margin):
    """只有鼠标框连同安全边距完全离开蓝框才视为框外。"""
    left, top, right, bottom = mouse.box
    bounds = np.float32([[left-margin, top-margin], [right+margin, top-margin],
                         [right+margin, bottom+margin], [left-margin, bottom+margin]])
    area, _ = cv2.intersectConvexConvex(blue, bounds)
    return area == 0


def station_candidates(detections, tolerance):
    """预览只显示有唯一电脑位置支持的插接候选，排除远处背景纹理。"""
    laptops = [item for item in detections if item.label == "laptop"]
    accepted = []
    for item in detections:
        if item.label != "receiver_inserted":
            accepted.append(item)
            continue
        if len(laptops) != 1:
            continue
        x, y = item.center
        left, top, right, bottom = laptops[0].box
        if not (left - tolerance <= x <= right + tolerance and top - tolerance <= y <= bottom + tolerance):
            continue
        accepted.append(item)
    return accepted


def gather(frame, detections, time, config, captured_at=None, *, preview=False):
    """鼠标框投影参考点取下边中点。插接状态仍需结合稳定的接口锚点。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = blue_corners(hsv, config)
    screen = screen_corners(hsv, config)
    detections = select_laptop(detections, screen, config["duplicate_laptop_iou"])
    if preview:
        detections = station_candidates(detections, config["usb_anchor_tolerance_px"])
    cursor = green_position(hsv, screen, config) if screen is not None else None
    targets = {}
    for label in ("laptop", "mouse", "usb_port", "receiver_free", "receiver_inserted"):
        matches = [item for item in detections if item.label == label]
        targets[label] = matches[0] if len(matches) == 1 else None
    mice = [item for item in detections if item.label == "mouse"]
    outside = blue is not None and bool(mice) and all(
        outside_station(item, blue, config["blue_edge_margin_px"]) for item in mice
    )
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
                           for state in ("receiver_free", "receiver_inserted")), captured_at, outside, len(detections))


def close_to(first, second, tolerance):
    """仅当两个点均存在且空间距离合理时返回确认。"""
    return first is not None and second is not None and hypot(first[0] - second[0], first[1] - second[1]) <= tolerance
