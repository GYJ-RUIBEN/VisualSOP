"""
文件名称：src/inspection.py
文件作用：拟合视觉等效 DPI 并检查有效性；在各目标位置记录实际独立采点；消除瞬时视觉信号抖动；串行推进 S00 至 S08 并处理复检
主要输入：视觉观测和工位参数
主要输出：采样点、等效 DPI 和检测状态
依赖模块：NumPy、vision
在整个项目中的位置：串行推进 S00 至 S08 并处理复检
"""
from dataclasses import asdict, dataclass
from math import isfinite

import cv2
import numpy as np

from src.vision import close_to, make_plane, same_geometry


# 拟合视觉等效 DPI 并检查有效性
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


# 在各目标位置记录实际独立采点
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


# 消除瞬时视觉信号抖动
class StableSignal:
    def __init__(self, seconds, frames, max_gap):
        self.seconds = seconds
        self.frames = frames
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.since = self.last = None
        self.count = 0

    def update(self, valid, now):
        """无证据、间隔过长或时间倒退时重新累计。"""
        if not valid:
            self.reset()
            return False
        if self.last is None or now <= self.last or now - self.last > self.max_gap:
            self.reset()
            self.since = now
        self.last = now
        self.count += 1
        return self.count >= self.frames and now - self.since >= self.seconds


# 串行推进 S00 至 S08 并处理复检
STEPS = ("初始化工位及标定", "鼠标进入蓝框", "未插入接收器及接口确认", "完全插接外观确认",
         "运动测试准备", "横向运动及等效 DPI", "综合质检判定", "归档及结果锁定", "拔出、移除及复位")


def validate_inspection(config):
    """拒绝重复、逆序、不覆盖全行程或允许相邻采点混淆的设置。"""
    points = config["capture_positions_mm"]
    if len(points) < 3 or not all(map(isfinite, points)) or points[0] != 0 or points[-1] != config["travel_mm"]:
        raise ValueError("采样点必须从 0 开始，至少三点，末点等于行程")
    increments = np.diff(points)
    if min(increments) <= 0 or not 0 <= config["allowed_overshoot_mm"] < min(increments):
        raise ValueError("采样点必须递增，超越容限必须小于间距")
    positive = ("pointer_gain", "target_dpi", "response_timeout_seconds", "motion_timeout_seconds",
                "minimum_stable_frames", "max_frame_gap_seconds")
    if any(not isfinite(config[key]) or config[key] <= 0 for key in positive):
        raise ValueError("增益、DPI、稳定帧与超时配置无效")
    if not 0 < config["dpi_tolerance"] < 1:
        raise ValueError("DPI 容差应是 0 到 1 之间的小数")


class StateMachine:
    def __init__(self, config, station, evidence, model_version, config_version):
        validate_inspection(config)
        self.c, self.s = config, station
        self.evidence = evidence
        # 先导模型只做标定和摆位检查，不连接生产记录或恢复历史任务。
        self.preview = evidence is None
        self.db = None if self.preview else evidence.database
        self.model_version = model_version
        self.config_version = config_version
        self.product = self.inspection = None
        self.pause = False
        self.storage_error = False
        self.completed = set()
        self.last = None
        self.result = self.pending = self.fit = None
        self.port = None
        self.retries = 0
        self.camera_geometry = None
        self.sample_rows = []
        self.motion_path = []
        self.calibration_evidence = self.empty_reference = None
        self.table = self.screen = self.trigger = None
        self.baseline = None
        self.response_time = None
        self.response_seen = False
        self.geometry_fault = False
        self.restart_requested = False
        self._enter(0, "请清空蓝框，显示 PointerTest 和四角标记")
        current = None if self.preview else self.db.latest_incomplete()
        if current:
            self.product, self.inspection = current["product_id"], current["id"]
            self.result = current["final_result"]
            self.recovered = True
            self.pause = True
            self.message = "恢复未清场产品。请确认工位身份，再选重新检测或清场"
        else:
            self.recovered = False

    def _enter(self, step, message):
        self.step = step
        self.message = message
        seconds = self.c["connection_stable_seconds"] if step in (2, 3) else self.c["position_stable_seconds"]
        if step == 8:
            seconds = self.c["station_clear_seconds"]
        self.signal = StableSignal(seconds, self.c["minimum_stable_frames"], self.c["max_frame_gap_seconds"])
        self.anchor_candidate = None

    def _write(self, step, obs, **kwargs):
        self.evidence.archive(self.product, self.inspection, f"S{step:02d}", STEPS[step], obs, **kwargs)

    def _finish(self, result, reason, obs, fit=None):
        """先记录综合判定，再归档锁定。S07 写入失败时下次仅重试该阶段。"""
        self.pending = (result, reason)
        self.fit = asdict(fit) if fit else None
        self._enter(6, reason)
        self._archive_result(obs)

    def _archive_result(self, obs):
        result, reason = self.pending
        if self.step == 6:
            self._write(6, obs, result=result, error=reason, data=self.fit)
            self.completed.add(6)
            self._enter(7, "正在归档")
        self._write(7, obs, result=result, error=reason, data=self.fit, fit=self.fit, final=result)
        self.completed.add(7)
        self.result = result
        self._enter(8, f"{result} · {reason}。请拔出接收器并移除鼠标")

    def _calibrate(self, obs):
        """两组视觉基准都稳定且工位空时记录基准。"""
        missing = []
        if obs.blue is None:
            missing.append("让蓝框四边完整入镜，移开遮挡")
        if obs.screen is None:
            missing.append("运行 pointer_test.py，让四个品红标记入镜")
        if obs.mouse_visible and not obs.mouse_outside:
            missing.append("先移走鼠标")
        self.message = " · ".join(missing) or "蓝框和屏幕已定位，请保持空框和镜头稳定"
        valid = not missing
        if valid and self.camera_geometry is not None:
            blue, screen = self.camera_geometry
            valid = same_geometry(blue, obs.blue, self.s["marker_drift_px"]) \
                and same_geometry(screen, obs.screen, self.s["marker_drift_px"])
        if not valid or self.camera_geometry is None:
            self.camera_geometry = (obs.blue, obs.screen) if obs.blue is not None and obs.screen is not None else None
        if not self.signal.update(valid, obs.time):
            return
        self.table = make_plane(obs.blue, self.s["roi_width_mm"], self.s["roi_height_mm"])
        self.screen = make_plane(obs.screen, self.s["screen_width_px"], self.s["screen_height_px"],
                                 self.s["marker_inset_px"])
        self.calibration_evidence = obs
        self.empty_reference = self._empty_image(obs)
        self.geometry_fault = False
        self.completed.add(0)
        if self.recovered and self.result:
            self._enter(8, "标定已恢复，请确认接收器已拔出且工位清空")
        elif self.recovered and not self.restart_requested:
            self._finish("REVIEW", "程序重启，上一轮实时证据中断", obs)
        else:
            self._enter(1, "请将单只鼠标完整放入蓝框")

    def _empty_image(self, obs):
        """桌面空框参照用于抑制把检测漏失误当成清场。"""


        scale = np.array([[160 / self.s["roi_width_mm"], 0, 0],
                          [0, 120 / self.s["roi_height_mm"], 0], [0, 0, 1]])
        gray = cv2.cvtColor(obs.frame, cv2.COLOR_BGR2GRAY)
        desk = cv2.warpPerspective(gray, scale @ self.table.matrix, (160, 120))
        return cv2.GaussianBlur(desk, (5, 5), 0)[5:-5, 5:-5]

    def _empty(self, obs):
        current = self._empty_image(obs).astype(np.float32)
        delta = current - self.empty_reference
        # 轻微全局亮度变化用中值补偿，局部差异过大仍视为物体或遮挡。
        return float(np.mean(np.abs(delta - np.median(delta)) > 28)) < 0.025

    def _evidence_is_still(self, obs):
        tol = self.s["marker_drift_px"]
        return same_geometry(self.table.corners, obs.blue, tol) and same_geometry(self.screen.corners, obs.screen, tol)

    def _start_product(self, obs):
        if self.inspection is None:
            self.product, self.inspection = self.db.create_inspection(
                self.c["target_dpi"], self.model_version, self.config_version, self.product
            )
        self._write(0, self.calibration_evidence, data={"table_corners": self.table.corners.tolist(),
                                                        "screen_corners": self.screen.corners.tolist()})
        self._write(1, obs, confidence=obs.mouse_confidence)
        self.completed.add(1)
        self._enter(2, "在画面内展示未插接接收器和空 USB 接口")

    def _sample(self, obs, sample):
        """同一张证据只对应一个真实采样位置。"""
        dx = sample.mouse_x_mm - self.trigger.origin
        actual = sample.cursor_x_px - self.trigger.cursor_origin
        data = {"mouse_x_mm": sample.mouse_x_mm, "cursor_x_px": sample.cursor_x_px,
                "actual_mm": dx, "target_mm": sample.target_mm, "elapsed_seconds": sample.elapsed,
                "expected_displacement": expected_displacement(dx, self.c["target_dpi"], self.c["pointer_gain"]),
                "actual_displacement": actual}
        shown = obs.annotated.copy()
        cv2.putText(shown, f"P{sample.index:02d}  {dx:.2f} mm  {actual:.1f} px", (18, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, .85, (60, 245, 220), 2, cv2.LINE_AA)
        from dataclasses import replace
        self._write(5, replace(obs, annotated=shown), point=f"P{sample.index:02d}", data=data)
        self.sample_rows.append(data)

    def _prepare(self, obs, mouse, cursor):
        """确认起点稳定且 1600 DPI 规划位移有足够空间。"""
        if mouse is None or cursor is None:
            self.signal.reset()
            self.baseline = None
            self.message = "请保持蓝框内鼠标和绿色指针可见"
            return
        required = expected_displacement(self.c["travel_mm"], max(self.c["planning_max_dpi"], self.c["target_dpi"]),
                                         self.c["pointer_gain"])
        edge = self._screen_margin
        if cursor[0] >= self.s["screen_width_px"] - required - edge or min(cursor[0], cursor[1]) <= edge \
                or cursor[1] >= self.s["screen_height_px"] - edge:
            self.signal.reset()
            self.message = "屏幕余量不足，请重置指针或缩短行程"
            return
        if mouse[0] + self.c["travel_mm"] >= self.s["roi_width_mm"]:
            self.signal.reset()
            self.message = "鼠标距蓝框右侧过近"
            return
        still = self.baseline is None or (close_to(self.baseline[0], mouse, 1.0)
                                           and close_to(self.baseline[1], cursor, 5.0))
        if not still or self.baseline is None:
            self.baseline = (mouse, cursor)
        if self.signal.update(still, obs.time):
            self._write(4, obs, data={"mouse_origin_mm": mouse, "cursor_origin_px": cursor})
            self.trigger = PositionTrigger(self.c, mouse[0], cursor[0], obs.time)
            self.motion_origin = mouse
            self.motion_path = [obs.mouse]
            self._sample(obs, self.trigger.samples[0])
            self.completed.add(4)
            self._enter(5, "请平稳向右移动鼠标，每个采样位置需连续观测")

    @property
    def _screen_margin(self):
        # 摄像头有效搜索区从标记中心开始，边缘阈值不得落在不可观测区。
        return max(self.c["screen_edge_px"], self.s["marker_inset_px"] + 1)

    def _move(self, obs, mouse, cursor):
        """只用同一摄像头帧比较实体运动与指针响应。"""
        if mouse is None or cursor is None:
            self._finish("REVIEW", "运动中视觉证据缺失或指针接近屏幕边缘", obs)
            return
        if min(cursor) < self._screen_margin or cursor[0] >= self.s["screen_width_px"] - self._screen_margin \
                or cursor[1] >= self.s["screen_height_px"] - self._screen_margin:
            self._finish("REVIEW", "指针接近屏幕边缘", obs)
            return
        dx = mouse[0] - self.trigger.origin
        dy = cursor[0] - self.trigger.cursor_origin
        if abs(mouse[1] - self.motion_origin[1]) > self.c["lateral_tolerance_mm"]:
            self._finish("REVIEW", "鼠标横向测试中偏离水平行程", obs)
            return
        if not self.response_seen and (dy < -self.c["min_response_px"]
                                       or (dx < self.c["min_motion_mm"] and abs(dy) >= self.c["min_response_px"])):
            self._finish("REVIEW", "指针抢先或反向移动，检查外部输入", obs)
            return
        if dx >= self.c["min_motion_mm"]:
            if self.response_time is None:
                self.response_time = obs.time
            if dy >= self.c["min_response_px"]:
                self.response_seen = True
            if not self.response_seen and obs.time - self.response_time >= self.c["response_timeout_seconds"]:
                result = "NG" if self.retries >= self.c["no_response_retries"] else "REVIEW"
                self._finish(result, "鼠标已移动但指针持续无响应", obs)
                return
        if obs.time - self.trigger.started > self.c["motion_timeout_seconds"]:
            self._finish("REVIEW", "等待有效运动超时，请重新执行行程", obs)
            return
        try:
            # 一轮等待无响应时可继续记录实际位置。采样点缺失时仍要求复检。
            sample = self.trigger.update(mouse[0], cursor[0], obs.time)
        except ValueError as error:
            self._finish("REVIEW", str(error), obs)
            return
        if sample:
            self._sample(obs, sample)
        if obs.mouse is not None and obs.mouse != self.motion_path[-1]:
            self.motion_path = [*self.motion_path[-149:], obs.mouse]
        if len(self.trigger.samples) == len(self.trigger.points) and self.response_seen:
            try:
                fit = fit_dpi(self.trigger.measurements(), self.c)
            except ValueError as error:
                self._finish("REVIEW", str(error), obs)
                return
            self.completed.add(5)
            self._finish(fit.result, "等效 DPI 合规" if fit.result == "PASS" else "等效 DPI 超差", obs, fit)

    def process(self, obs):
        """在工作线程推进状态。归档失败则暂停，界面显示具体原因。"""
        self.last = obs
        if self.pause:
            return
        try:
            if self.step == 0:
                self._calibrate(obs)
                return
            if self.step in (6, 7):
                self._archive_result(obs)
                return
            if not self._evidence_is_still(obs):
                self.signal.reset()
                if self.preview:
                    self.completed.discard(1)
                if self.step == 5:
                    self._finish("REVIEW", "运动中标定丢失或镜头移动", obs)
                # 标记短时遮挡可以等待；稳定新位置必须重新标定。
                elif obs.blue is not None and obs.screen is not None:
                    self.geometry_fault = True
                    self.pause = True
                    self.message = "标定变化，请重新标定"
                else:
                    self.message = "等待蓝框和屏幕标记可见"
                return
            mouse = self.table.to_plane(obs.mouse) if obs.mouse else None
            cursor = self.screen.to_plane(obs.cursor) if obs.cursor else None
            if self.step == 1:
                ready = self.signal.update(mouse is not None and obs.station_visible, obs.time)
                if obs.mouse_outside:
                    self.message = "鼠标在蓝框外，请完整放入蓝框"
                elif not obs.mouse_visible and not self._empty(obs):
                    self.message = "蓝框内画面有变化，模型未确认鼠标。请移开手并检查对焦"
                elif not obs.mouse_visible:
                    self.message = "未检出鼠标，请放入蓝框并移开手"
                elif mouse is None:
                    self.message = "请让单只鼠标完整位于蓝框内，避开边缘"
                elif not obs.station_visible:
                    self.message = "鼠标已入框，请让一台笔记本清晰入镜"
                else:
                    self.message = "鼠标和电脑已检出，请保持稳定"
                if self.preview:
                    if ready:
                        self.completed.add(1)
                        self.message = "摆位检查通过 · 先导权重仅预览，后续质检未启用"
                    else:
                        self.completed.discard(1)
                elif ready:
                    self._start_product(obs)
            elif self.step == 2:
                eligible = mouse is not None and obs.usb_port is not None and obs.free is not None \
                    and obs.inserted is None and not obs.ambiguous_receivers
                if self.anchor_candidate is None or not close_to(
                    self.anchor_candidate, obs.usb_port, self.s["usb_anchor_tolerance_px"] / 2
                ):
                    self.anchor_candidate = obs.usb_port
                    self.signal.reset()
                if self.signal.update(eligible, obs.time):
                    self.port = self.anchor_candidate
                    self._write(2, obs, data={"port_center_px": self.port})
                    self.completed.add(2)
                    self._enter(3, "请完全插接接收器，保持接口附近清晰")
            elif self.step == 3:
                inserted = close_to(self.port, obs.inserted, self.s["usb_anchor_tolerance_px"])
                if self.signal.update(mouse is not None and obs.station_visible and inserted and obs.free is None
                                      and not obs.ambiguous_receivers, obs.time):
                    self._write(3, obs, confidence=obs.inserted_confidence)
                    self.completed.add(3)
                    self._enter(4, "请将指针和鼠标放到测试起点")
            elif self.step in (4, 5):
                attached = obs.station_visible and obs.free is None and not obs.ambiguous_receivers \
                    and close_to(self.port, obs.inserted, self.s["usb_anchor_tolerance_px"])
                if not attached:
                    if self.step == 5:
                        self._finish("REVIEW", "运动中接收器插接证据缺失", obs)
                    else:
                        self.signal.reset()
                        self.message = "等待接收器完全插接证据"
                    return
                if self.step == 4:
                    self._prepare(obs, mouse, cursor)
                else:
                    self._move(obs, mouse, cursor)
            elif self.step == 8:
                visible_port = obs.usb_port is not None and (
                    self.port is None or close_to(self.port, obs.usb_port, self.s["usb_anchor_tolerance_px"])
                )
                empty = not obs.mouse_visible and visible_port and obs.free is not None \
                    and obs.inserted is None and not obs.ambiguous_receivers and self._empty(obs)
                if self.signal.update(empty, obs.time):
                    self._write(8, obs, removed=True, result="DONE")
                    self.product = self.inspection = self.result = self.pending = self.fit = self.port = None
                    self.sample_rows.clear()
                    self.motion_path.clear()
                    self.completed = {0}
                    self.retries = 0
                    self.recovered = False
                    self._enter(1, "清场完成，请放入下一只鼠标")
        except (OSError, ValueError, RuntimeError) as error:
            self.pause = True
            self.storage_error = True
            self.message = f"处理或证据归档失败：{error}"
        except Exception as error:
            self.pause = True
            self.storage_error = True
            self.message = f"数据库或检测异常：{error}"

    def command(self, action):
        """界面只能暂停、复检、重标定或记录人工作出的 NG，无法生成 PASS。"""
        if action == "pause":
            if self.step == 5 and self.last:
                self._finish("REVIEW", "运动阶段被操作员暂停", self.last)
            self.pause = True
            self.message = "已暂停"
        elif action == "resume" and not (self.geometry_fault or self.recovered and self.step == 0):
            if self.storage_error and self.step not in (6, 7):
                self.message = "归档中断，请确认存储状态后重新检测"
                return
            self.pause = False
            self.storage_error = False
            self.signal.reset()
        elif action in ("retry", "calibrate"):
            if action == "calibrate" and self.result is not None:
                self.recovered, self.pause = True, False
                self.camera_geometry = None
                self._enter(0, "请清空蓝框后重新标定并确认清场")
                return
            if self.recovered and self.step == 0 and action == "calibrate":
                self.restart_requested = False
                self.pause = False
                self._enter(0, "在移除产品后重新获取空框及屏幕基准")
                return
            if self.inspection is not None:
                if self.result == "PASS":
                    self.message = "PASS 已锁定，请先完成清场"
                    return
                if self.result is None:
                    if self.last is None:
                        self.message = "等待可用图像以归档上一轮"
                        return
                    if self.pending is not None:
                        self._archive_result(self.last)
                    else:
                        self._finish("REVIEW", "操作员要求重新检测或重新标定", self.last)
                if self.pending and "持续无响应" in self.pending[1]:
                    self.retries += 1
                self.inspection = None
            self.result = self.pending = self.fit = self.port = self.trigger = self.baseline = None
            self.response_time = None
            self.response_seen = False
            self.sample_rows.clear()
            self.motion_path.clear()
            self.pause = self.storage_error = False
            self.recovered = False
            self.completed = {0} if self.table is not None else set()
            if action == "calibrate" or self.geometry_fault or self.table is None:
                self.camera_geometry = None
                self.completed.clear()
                self._enter(0, "请清空蓝框后重新标定")
            else:
                self._enter(1, "复检沿用当前产品编号，请重新开始")
        elif action in ("review", "manual_ng") and self.inspection and not self.result and self.last \
                and self.pending is None and not self.storage_error and not self.recovered:
            result = "REVIEW" if action == "review" else "NG"
            self._finish(result, "操作员记录人工复检" if result == "REVIEW" else "操作员确认不合格", self.last)
