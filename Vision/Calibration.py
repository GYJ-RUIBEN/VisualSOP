"""
文件名称：Vision/Calibration.py
文件作用：计算桌面与屏幕独立透视映射
主要输入：像素角点、毫米尺寸或物理分辨率
主要输出：可用于点投影的 Plane
依赖模块：OpenCV、NumPy
在整个项目中的位置：空间标定
"""
from dataclasses import dataclass

import cv2
import numpy as np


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
