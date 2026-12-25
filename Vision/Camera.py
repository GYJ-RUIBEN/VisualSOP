"""
文件名称：Vision/Camera.py
文件作用：采集摄像头并保留最新有效帧
主要输入：设备索引、帧尺寸与帧率
主要输出：BGR 帧、单调时间与 UTC 采集时间
依赖模块：OpenCV、threading、queue
在整个项目中的位置：摄像头采集
"""
import threading
import time
from datetime import datetime, timezone
from queue import Empty, Full, Queue

import cv2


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
