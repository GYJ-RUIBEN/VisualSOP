"""
文件名称：Vision/PreviewDetector.py
文件作用：执行离线预览的已验证类别检测及小目标裁切试验。
主要输入：原始 BGR 图、已加载模型和类别配置。
主要输出：原图坐标的检测框及类别置信度。
依赖模块：Ultralytics、Vision.Detector。
在整个项目中的位置：离线预览与回归评估共用。
"""
from Vision.Detector import overlap


def predictions(net, image, names, size, device, conf=.25, iou=.7):
    """仅请求已选择语义的类别，保留模型返回的原图像素坐标。"""
    ids = [key for key, name in net.names.items() if name in names]
    if len(ids) != len(names):
        raise ValueError(f"权重不支持这些检测类别：{names}")
    result = net.predict(image, imgsz=size, conf=conf, iou=iou, classes=ids,
                         device=device, verbose=False)[0]
    return [{"class": net.names[int(cls)], "box": box, "confidence": conf_} for
            *box, conf_, cls in result.boxes.data.cpu().tolist()]


def tiled_predictions(net, image, classes, size, device, conf=.25, iou=.7):
    """先整图检测，再用四个重叠区域保留原生细节，过滤裁切边缘并合并同类框。"""
    found = predictions(net, image, classes, size, device, conf, iou)
    height, width = image.shape[:2]
    tile_height, tile_width = round(.62 * height), round(.62 * width)
    if min(tile_height, tile_width) < 80:
        return found
    for y in (0, height - tile_height):
        for x in (0, width - tile_width):
            tile = image[y:y+tile_height, x:x+tile_width]
            for detection in predictions(net, tile, classes, size, device, conf, iou):
                left, top, right, bottom = detection["box"]
                # 内部裁切边缘上的框可能只含目标的一部分。外侧图像边缘仍保留。
                if ((x and left < 3) or (y and top < 3)
                        or (x + tile_width < width and right > tile_width - 3)
                        or (y + tile_height < height and bottom > tile_height - 3)):
                    continue
                found.append({**detection, "box": [left+x, top+y, right+x, bottom+y]})
    merged = []
    for candidate in sorted(found, key=lambda value: value["confidence"], reverse=True):
        if not any(previous["class"] == candidate["class"] and overlap(previous["box"], candidate["box"]) >= .45
                   for previous in merged):
            merged.append(candidate)
    return merged
