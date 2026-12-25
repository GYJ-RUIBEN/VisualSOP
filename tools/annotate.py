"""
文件名称：tools/annotate.py
文件作用：登记人工确认的 YOLO 标签
主要输入：原图、标签、来源许可及采集组
主要输出：pending 或 verified 标注清单
依赖模块：tools.check、tools.project
在整个项目中的位置：数据标注
"""
import argparse
import hashlib
import json

from tools.check import read_image, read_labels
from tools.project import ROOT, project_path


def main():
    parser = argparse.ArgumentParser(description="对于全遮挡、部分插接或歧义的图片，记录为 pending")
    parser.add_argument("--image", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--group", required=True, help="同设备、场景或视频要共用分组")
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--author", required=True)
    parser.add_argument("--manifest", default="data/processed/Sources/local.jsonl")
    parser.add_argument("--review", choices=("pending", "verified"), default="pending")
    args = parser.parse_args()
    image_path = project_path(args.image)
    manifest = project_path(args.manifest)
    source_path = image_path.relative_to(ROOT).as_posix()
    height, width = read_image(image_path).shape[:2]
    labels = read_labels(project_path(args.labels))
    boxes = [[cls, (x - w / 2) * width, (y - h / 2) * height, w * width, h * height]
             for cls, x, y, w, h in labels]
    record = {"image": source_path, "source": args.source, "group": args.group, "license": args.license,
              "author": args.author, "review": args.review, "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
              "width": width, "height": height, "boxes_xywh": boxes}
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()] if manifest.exists() else []
    rows = [row for row in rows if row["image"] != source_path]
    rows.append(record)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(manifest)
    print(f"{args.review}: {source_path}（{len(boxes)} 框）")


if __name__ == "__main__":
    main()
