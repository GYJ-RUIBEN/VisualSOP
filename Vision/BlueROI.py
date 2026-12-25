"""
文件名称：Vision/BlueROI.py
文件作用：识别蓝色胶带内边界和位置关系
主要输入：HSV 图、阈值及候选鼠标框
主要输出：唯一内框四角和完整入框状态
依赖模块：OpenCV、NumPy、Vision.Calibration
在整个项目中的位置：传统视觉
"""
import cv2
import numpy as np

from Vision.Calibration import ordered_quad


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
