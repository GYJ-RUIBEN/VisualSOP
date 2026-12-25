"""
文件名称：Algorithm/PositionTrigger.py
文件作用：在各目标位置记录实际独立采点
主要输入：实体毫米坐标、指针像素与帧时间
主要输出：带点号、实际位移信息的采样
依赖模块：dataclasses、math
在整个项目中的位置：位置触发
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Sample:
    index: int
    target_mm: float
    mouse_x_mm: float
    cursor_x_px: float
    elapsed: float


class PositionTrigger:
    def __init__(self, config, mouse_x, cursor_x, now):
        self.config = config
        self.points = config["capture_positions_mm"]
        self.origin = mouse_x
        self.cursor_origin = cursor_x
        self.started = self.last = now
        self.maximum = 0.0
        self.near_count = 0
        self.samples = [Sample(0, 0.0, mouse_x, cursor_x, 0.0)]

    def update(self, mouse_x, cursor_x, now):
        """连续两帧跨阈值后只取当前实际位置，越过多个点则整次需要复检。"""
        if not all(map(isfinite, (mouse_x, cursor_x, now))) or now <= self.last:
            raise ValueError("运动帧或时间无效")
        if now - self.last > self.config["max_frame_gap_seconds"]:
            raise ValueError("运动帧中断，请减速并重新检测")
        self.last = now
        dx = mouse_x - self.origin
        if dx < self.maximum - self.config["reverse_tolerance_mm"]:
            raise ValueError("鼠标发生反向运动，请复位重测")
        self.maximum = max(self.maximum, dx)
        index = len(self.samples)
        if index >= len(self.points):
            return None
        target = self.points[index]
        if (index + 1 < len(self.points) and dx >= self.points[index + 1]) \
                or dx > target + self.config["allowed_overshoot_mm"]:
            raise ValueError("采样点跳过，请降低鼠标移动速度")
        self.near_count = self.near_count + 1 if dx >= target else 0
        if self.near_count < 2:
            return None
        sample = Sample(index, target, mouse_x, cursor_x, now - self.started)
        self.samples.append(sample)
        self.near_count = 0
        return sample

    def measurements(self):
        """将实际采样坐标转换为相对初始位置的成对观测。"""
        return [(point.mouse_x_mm - self.origin, point.cursor_x_px - self.cursor_origin)
                for point in self.samples]
