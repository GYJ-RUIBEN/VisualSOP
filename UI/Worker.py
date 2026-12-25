"""
文件名称：UI/Worker.py
文件作用：连接图像处理、SOP 和界面快照
主要输入：摄像头配置、工位配置和人工命令
主要输出：最新画面、测量与状态
依赖模块：OpenCV、NumPy、Vision、SOP、Database
在整个项目中的位置：工作台后台
"""
import hashlib
import json
import logging
import threading
import time
from queue import Empty, Full, Queue

import cv2
import numpy as np

from Database.Capture import Evidence
from Database.Database import Database
from SOP.StateMachine import StateMachine
from Vision.Camera import Camera
from Vision.Detector import Detector
from Vision.SpatialRelation import gather
from Project import CLASSES, ROOT, project_path


def deployment_approved(weight, digest, *, commissioning=False):
    """结论生成须由同一权重的五类测试记录和现场验收显式授权。"""
    approval = weight.with_suffix(".qualification.json")
    if not approval.is_file():
        return False
    try:
        record = json.loads(approval.read_text(encoding="utf-8"))
        coverage = record["test_instances"]
        return record["sha256"] == digest and (commissioning or record["site_accepted"] is True) and all(
            isinstance(coverage.get(label), int) and coverage[label] > 0 for label in CLASSES
        )
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        return False


class Worker:
    def __init__(self, camera, station, inspection, database):
        self.camera_config = camera
        self.station = station
        self.inspection = inspection
        self.database = database
        self.commands = Queue(maxsize=16)
        self.output = Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="VisualSOP-Inference", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _publish(self, event):
        """界面拥堵时保留最新快照，证据归档独立由 SOP 串行完成。"""
        try:
            self.output.put_nowait(event)
        except Full:
            try:
                self.output.get_nowait()
            except Empty:
                pass
            self.output.put_nowait(event)

    def _run(self):
        camera = Camera(self.camera_config)
        try:
            self._publish({"message": "正在加载模型和摄像头"})
            settings = self.camera_config.copy()
            desired = project_path(settings["weight"])
            is_primary = desired.is_file()
            if not is_primary:
                # 配置权重缺失时只允许回退到五类权重。COCO 八十类模型没有 USB 三类，
                # 用它顶替会让界面只出笔记本和鼠标，看起来像“什么都检测不出来”。
                for candidate in ("Weights/preview_v2.pt", "Weights/preview_v1.pt"):
                    if project_path(candidate).is_file():
                        settings["weight"] = candidate
                        break
                else:
                    self._publish({"message": f"找不到可用权重：{desired} 不存在，Weights 下也没有五类权重",
                                   "error": True})
                    return
            try:
                detector = Detector(settings, require_five=True)
            except ValueError as error:
                self._publish({"message": f"权重不可用：{error}", "error": True})
                return
            qualified = self.station["calibration_confirmed"] and is_primary \
                and self.camera_config.get("workflow_enabled", False)
            # 先导权重仅允许观察，不生成质检结论。
            qualified &= not any(part.startswith(("smoke_", "pilot_")) for part in desired.parts)
            model_path = project_path(settings["weight"])
            digest = hashlib.sha256()
            with model_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            hash_value = digest.hexdigest()
            model_id = model_path.name + "@" + hash_value[:12]
            commissioning = self.camera_config.get("commissioning_mode", False)
            qualified = qualified and deployment_approved(model_path, hash_value, commissioning=commissioning)
            evidence_root = None
            if commissioning and qualified:
                evidence_root = ROOT / "InspectionData" / "Commissioning"
                self.database = Database(evidence_root / "inspection.db")
            config_id = hashlib.sha256(json.dumps([settings, self.station, self.inspection], sort_keys=True).encode()
                                        ).hexdigest()[:12]
            machine = StateMachine(self.inspection, self.station, Evidence(self.database, evidence_root), model_id, config_id) \
                if qualified else None
            camera.start()
            previous = None
            rate = 0.0
            ui_time = time.monotonic()
            counts_time = 0
            counts = {}
            while not self.stop_event.is_set():
                while True:
                    try:
                        action = self.commands.get_nowait()
                    except Empty:
                        break
                    if action == "calibrate":
                        detector.reset()
                    if machine:
                        try:
                            machine.command(action)
                        except Exception as error:
                            logging.exception("操作失败")
                            machine.message = f"操作失败：{error}"
                            machine.pause = True
                try:
                    timestamp, captured_at, frame = camera.frames.get(timeout=.20)
                except Empty:
                    if camera.error:
                        if machine and machine.step == 5 and machine.last:
                            # 保存最后一张实际帧，记录后续画面丢失的原因。
                            machine._finish("REVIEW", camera.error, machine.last)
                        self._publish({"message": camera.error, "error": True})
                        break
                    continue
                detections = detector.detect(frame, machine is not None and machine.step in (2, 3, 8), timestamp)
                obs = gather(frame, detections, timestamp, self.station, captured_at)
                now = time.monotonic()
                if previous is not None and now > previous:
                    current = 1 / (now - previous)
                    rate = current if not rate else .9 * rate + .1 * current
                previous = now
                if machine:
                    machine.process(obs)
                    if len(machine.motion_path) > 1:
                        path = np.rint(machine.motion_path).astype(np.int32)
                        cv2.polylines(obs.annotated, [path], False, (120, 215, 230), 2)
                if now - ui_time < .08:
                    continue
                if now - counts_time >= 1.0:
                    counts = self.database.stats()
                    counts_time = now
                event = {"frame": obs.annotated, "fps": rate, "counts": counts, "model_id": model_id,
                         "message": "预览模式：需五类评估及现场验收记录、实测标定和启用质检配置"}
                if machine:
                    event.update(step=machine.step, commissioning=commissioning,
                                 evidence_root=evidence_root, database=self.database, completed=tuple(machine.completed), product=machine.product,
                                 fit=machine.fit, result=machine.result, message=machine.message,
                                 paused=machine.pause, locked=machine.result is not None,
                                 samples=tuple(machine.sample_rows), has_task=machine.inspection is not None,
                                 error=machine.storage_error)
                self._publish(event)
                ui_time = now
        except Exception as error:
            logging.exception("视觉线程异常")
            self._publish({"message": f"视觉线程异常：{error}", "error": True})
        finally:
            if camera.thread.ident is not None:
                camera.stop()
