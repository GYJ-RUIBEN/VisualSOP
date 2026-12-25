"""
文件名称：Algorithm/DPI.py
文件作用：拟合视觉等效 DPI 并检查有效性
主要输入：实体毫米与屏幕像素的同步采样
主要输出：量测、拟合残差及测量结论
依赖模块：NumPy、dataclasses
在整个项目中的位置：性能测量
"""
from dataclasses import dataclass

import numpy as np


def expected_displacement(mm, dpi, gain):
    """将实际毫米位移换算为指定增益下的理论屏幕像素位移。"""
    return mm / 25.4 * dpi * gain


@dataclass(frozen=True)
class Measurement:
    dpi: float
    error_percent: float
    slope: float
    intercept: float
    rms_residual_px: float
    max_residual_px: float
    r2: float
    samples: int
    result: str


def fit_dpi(samples, config):
    """只有覆盖完整行程、拟合稳定且正向移动的样本可用于 DPI 判定。"""
    data = np.asarray(samples, dtype=float)
    if data.shape != (len(config["capture_positions_mm"]), 2) or len(data) < 3 or not np.isfinite(data).all():
        raise ValueError("有效采样不足或含无效坐标")
    x, y = data.T
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0) or x[-1] - x[0] < config["travel_mm"]:
        raise ValueError("运动不单调或未完成配置行程")
    gain = config["pointer_gain"]
    target = config["target_dpi"]
    if not np.isfinite([gain, target]).all() or min(gain, target) <= 0:
        raise ValueError("指针增益及标准 DPI 必须为正数")
    # 用实际 x 坐标拟合；截距吸收基线偏差，不代替测量校验。
    design = np.column_stack((x, np.ones(len(x))))
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - (slope * x + intercept)
    residual_max = np.abs(residual).max()
    total_variation = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (residual ** 2).sum() / total_variation
    if slope <= 0 or r2 < config["minimum_fit_r2"] or residual_max > config["maximum_residual_px"]:
        raise ValueError("等效 DPI 拟合不可靠")
    dpi = 25.4 * slope / gain
    error = abs(dpi - target) / target
    return Measurement(float(dpi), float(error * 100), float(slope), float(intercept),
                       float(np.sqrt(np.mean(residual ** 2))), float(residual_max), float(r2), len(x),
                       "PASS" if error <= config["dpi_tolerance"] else "NG")
