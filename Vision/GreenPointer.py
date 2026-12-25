"""
文件名称：Vision/GreenPointer.py
文件作用：识别屏幕标记及屏幕指针
主要输入：HSV 帧、屏幕区域与颜色配置
主要输出：屏幕四角和绿色圆点中心
依赖模块：OpenCV、NumPy、Vision.Calibration
在整个项目中的位置：传统视觉
"""
import cv2
import numpy as np

from Vision.Calibration import ordered_quad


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
    points = components(mask, 6, max(100, hsv.shape[0] * hsv.shape[1] // 400))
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
