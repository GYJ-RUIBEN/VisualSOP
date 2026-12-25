"""
文件名称：Database/Database.py
文件作用：管理 SQLite 结构、事务及编号
主要输入：产品、任务、工序和采样记录
主要输出：持久化记录、编号和查询结果
依赖模块：sqlite3、pathlib、Project
在整个项目中的位置：质量追溯
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from Project import ROOT


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  product_type TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inspections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  product_id INTEGER NOT NULL REFERENCES products(id),
  start_time TEXT NOT NULL,
  end_time TEXT,
  target_dpi REAL NOT NULL,
  measured_dpi REAL,
  error_percent REAL,
  final_result TEXT CHECK(final_result IN ('PASS','NG','REVIEW')),
  model_version TEXT NOT NULL,
  config_version TEXT NOT NULL,
  measurement_data TEXT,
  removed_time TEXT
);
CREATE TABLE IF NOT EXISTS step_records (
  id INTEGER PRIMARY KEY,
  inspection_id INTEGER NOT NULL REFERENCES inspections(id),
  step_code TEXT NOT NULL,
  step_name TEXT NOT NULL,
  attempt_no INTEGER NOT NULL,
  timestamp TEXT NOT NULL,
  result TEXT NOT NULL,
  confidence REAL,
  error_reason TEXT,
  measurement_data TEXT,
  UNIQUE(inspection_id, step_code, attempt_no)
);
CREATE TABLE IF NOT EXISTS capture_records (
  id INTEGER PRIMARY KEY,
  step_record_id INTEGER NOT NULL REFERENCES step_records(id),
  capture_point TEXT NOT NULL,
  original_image_path TEXT NOT NULL UNIQUE,
  annotated_image_path TEXT NOT NULL UNIQUE,
  mouse_x_mm REAL,
  cursor_x_px REAL,
  expected_displacement REAL,
  actual_displacement REAL,
  measurement_data TEXT,
  timestamp TEXT NOT NULL,
  UNIQUE(step_record_id, capture_point)
);
CREATE INDEX IF NOT EXISTS ix_inspections_product ON inspections(product_id, id);
CREATE INDEX IF NOT EXISTS ix_inspections_end ON inspections(end_time);
"""


class Database:
    def __init__(self, path=None):
        self.path = path or ROOT / "InspectionData" / "inspection.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(capture_records)")}
            if "measurement_data" not in columns:
                connection.execute("ALTER TABLE capture_records ADD COLUMN measurement_data TEXT")

    @contextmanager
    def connect(self):
        """每个线程独立连接，自动提交或回滚并关闭。"""
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=FULL")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def create_inspection(self, target, model, config, product=None):
        """新产品分配唯一产品号。复检沿用同产品号，新建独立任务号。"""
        with self.connect() as connection:
            if product is None:
                product = connection.execute(
                    "INSERT INTO products(product_type,created_at) VALUES(?,?)", ("wireless_mouse", utc_now())
                ).lastrowid
            inspection = connection.execute(
                "INSERT INTO inspections(product_id,start_time,target_dpi,model_version,config_version)"
                " VALUES(?,?,?,?,?)", (product, utc_now(), target, model, config)
            ).lastrowid
        return product, inspection

    def latest_incomplete(self):
        """重启后恢复尚未确认移除的产品，避免重复分配编号。"""
        with self.connect() as connection:
            return connection.execute(
                "SELECT * FROM inspections WHERE removed_time IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()

    def stats(self):
        """每个产品只按最新任务计数。复检中先从批次结果移除。"""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT final_result,COUNT(*) AS n FROM inspections"
                " WHERE id IN (SELECT MAX(id) FROM inspections GROUP BY product_id)"
                " AND final_result IS NOT NULL GROUP BY final_result"
            ).fetchall()
        return {row["final_result"]: row["n"] for row in rows}

    def history(self, product):
        """一次关联查询返回工序与照片，用于历史界面和导出。"""
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT i.id AS inspection_id, i.product_id, i.start_time, i.end_time, i.final_result,
                       i.target_dpi, i.measured_dpi, i.error_percent, i.model_version, i.config_version,
                       i.measurement_data AS fit_data, s.step_code, s.step_name, s.attempt_no,
                       s.result AS step_result, s.error_reason, s.measurement_data,
                       c.capture_point, c.original_image_path, c.annotated_image_path, c.mouse_x_mm,
                       c.cursor_x_px, c.expected_displacement, c.actual_displacement,
                       c.measurement_data AS capture_data,
                       COALESCE(c.timestamp,s.timestamp,i.start_time) AS timestamp
                FROM inspections i LEFT JOIN step_records s ON s.inspection_id=i.id
                LEFT JOIN capture_records c ON c.step_record_id=s.id
                WHERE i.product_id=? ORDER BY i.id,s.id,c.id
                """, (product,)).fetchall()
        return [dict(row) for row in rows]


def serialize(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False) if value is not None else None
