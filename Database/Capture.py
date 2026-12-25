"""
文件名称：Database/Capture.py
文件作用：归档原图、标注图、工序和结论
主要输入：同一摄像头帧及已有任务编号
主要输出：关联的照片路径和已提交工序
依赖模块：OpenCV、SQLite 层、pathlib
在整个项目中的位置：证据归档
"""
import os
from uuid import uuid4

import cv2

from Database.Database import serialize, utc_now
from Project import ROOT


class Evidence:
    def __init__(self, database, root=None):
        self.database = database
        self.root = root or ROOT / "InspectionData"

    def archive(self, product, inspection, step, name, observation, *, result="DONE", error=None,
                data=None, confidence=None, point="FRAME", attempt=1, fit=None, final=None, removed=False):
        """写图失败时回滚同次写入。崩溃遗留文件使用唯一名保留，绝不覆盖历史。"""
        directory = self.root / "Products" / f"MOUSE-{product:06d}" / f"TEST-{inspection:06d}" / step
        directory.mkdir(parents=True, exist_ok=True)
        stamp = utc_now()
        acquired_at = observation.captured_at or stamp
        created = []
        photo_paths = []
        try:
            suffix = uuid4().hex[:10]
            for kind, image in [("original", observation.frame), ("annotated", observation.annotated)]:
                success, buffer = cv2.imencode(".jpg", image)
                if not success or buffer.size == 0:
                    raise OSError(f"{kind} 图片编码失败")
                path = directory / f"{point}_A{attempt:02d}_{suffix}_{kind}.jpg"
                with path.open("xb") as handle:
                    created.append(path)
                    handle.write(buffer.tobytes())
                    handle.flush()


                    os.fsync(handle.fileno())
                photo_paths.append(path.relative_to(self.root).as_posix())
            values = data or {}
            with self.database.connect() as connection:
                connection.execute(
                    "INSERT OR IGNORE INTO step_records"
                    "(inspection_id,step_code,step_name,attempt_no,timestamp,result,confidence,error_reason,measurement_data)"
                    " VALUES(?,?,?,?,?,?,?,?,?)",
                    (inspection, step, name, attempt, stamp, result, confidence, error, serialize(data)),
                )
                step_id = connection.execute(
                    "SELECT id FROM step_records WHERE inspection_id=? AND step_code=? AND attempt_no=?",
                    (inspection, step, attempt),
                ).fetchone()[0]
                connection.execute(
                    "INSERT INTO capture_records(step_record_id,capture_point,original_image_path,annotated_image_path,"
                    "mouse_x_mm,cursor_x_px,expected_displacement,actual_displacement,measurement_data,timestamp)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (step_id, point, *photo_paths, values.get("mouse_x_mm"), values.get("cursor_x_px"),
                     values.get("expected_displacement"), values.get("actual_displacement"), serialize(data), acquired_at),
                )
                if final:
                    changed = connection.execute(
                        "UPDATE inspections SET end_time=?,final_result=?,measured_dpi=?,error_percent=?,measurement_data=?"
                        " WHERE id=? AND final_result IS NULL",
                        (stamp, final, fit.get("dpi") if fit else None, fit.get("error_percent") if fit else None,
                         serialize(fit), inspection),
                    )
                    if changed.rowcount != 1:
                        raise ValueError("结果已锁定")
                if removed:
                    connection.execute(
                        "UPDATE inspections SET removed_time=? WHERE product_id=? AND removed_time IS NULL",
                        (stamp, product),
                    )
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
