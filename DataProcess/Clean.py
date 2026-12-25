"""
文件名称：DataProcess/Clean.py
文件作用：从源级检查坏图及精确重复
主要输入：许可来源和原始图像清单
主要输出：保留问题原图时的审查报告
依赖模块：DataProcess.Check、hashlib
在整个项目中的位置：数据清洗
"""
import argparse
import hashlib
import json
from pathlib import Path

from DataProcess.Check import read_image
from Project import project_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", default="Dataset/Sources/raw_check.json")
    args = parser.parse_args()
    problems = []
    seen = {}
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = project_path(row["image"])
        try:
            image = read_image(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                problems.append({"image": row["image"], "same_as": seen[digest], "issue": "exact_duplicate"})
            if row.get("sha256") and row["sha256"] != digest:
                problems.append({"image": row["image"], "issue": "hash_changed"})
            if row.get("width") and (row["height"], row["width"]) != image.shape[:2]:
                problems.append({"image": row["image"], "issue": "dimensions_changed"})
            seen[digest] = row["image"]
        except (ValueError, OSError) as error:
            problems.append({"image": row["image"], "issue": str(error)})
    project_path(args.output).write_text(json.dumps(problems, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"不同原图 {len(seen)}，问题 {len(problems)}")


if __name__ == "__main__":
    main()
