# Mouse（类别 1：鼠标）数据集采集与标注说明

> 生成日期：2026-12-26  
> 数据集根目录：`data/processed/Mouse/`  
> 训练配置：`configs/DataMouse.yaml`  
> 说明文件：`manifest.csv`（逐框：来源/来源 ID/许可/标注方式/像素框/哈希/分组）、`sources.csv`（各来源汇总）、`Sources/split.jsonl`（逐图：split/group/sha256，供 `train.py` full 模式分组校验）

---

## 1. 任务与类别定义

- 目标：为 YOLO26s 五类检测训练补充 **类别 1 = `mouse`（鼠标，含无线/有线/各角度/各品牌）** 的真实场景照片与矩形框标注。
- 类别编号与现有 `configs/Data.yaml` 完全一致：`0 laptop / 1 mouse / 2 receiver_free / 3 usb_port / 4 receiver_inserted`；本数据集 `class_id` 恒为 `1`。
- 本数据集只标注鼠标：同一画面中的笔记本、键盘、接收器、桌面杂物等其他物体不标注；画面中存在多只鼠标时全部标注。
- 文件名一一对应：`images/{split}/mouse_XXXXXX.jpg` ↔ `labels/{split}/mouse_XXXXXX.txt` ↔ `annotated/{split}/mouse_XXXXXX.jpg`（**有多少张原图就有多少个标注文件和标注预览图**）。
- 因组员负责的鼠标数据集（`Computer-Mouse.v14i.yolo26.zip`）传输中断未送达，本版由公开数据集 + Wikimedia Commons 实拍照片 + 项目已有自采图重新组集，所有来源、许可与标注方式均记录在 `manifest.csv` 与 `sources.csv`。

---

## 2. 数据来源与标注方式

| 来源（manifest `source`） | 图像数 | 框数 | 标注方式 | 许可说明 |
|---|---|---|---|---|
| `coco`：COCO 2017 train/val 中 `mouse` 类别 | 1887 | 2229 | 人工标注框（原数据集 GT） | 标注 CC BY 4.0；每张图片的 Flickr 许可记录在 manifest 的 `license` 列 |
| `openimages`：Open Images V5/V6 中 `Computer mouse`（/m/020lf）train/val/test | 579 | 683 | 人工标注框（原数据集 GT） | 标注 CC BY 4.0（Google）；Open Images 标注图片为 CC BY 2.0 |
| `kaggle_mousebook`：Kaggle `choemarco/mouse-book` 的 mouse 子集 | 608 | 772 | 人工标注框（原数据集 GT，类别 0 重映射为 1） | Kaggle 公开数据集，未声明许可（仅用于学术研究，见第 8 节） |
| `deskdataset`：HuggingFace `hhh134/YOLO-DeskDataset` 中类别 9=`mouse` 的非增强子集 | 346 | 359 | 人工标注框（原数据集 GT，类别 9 重映射为 1） | 公开 HF 数据集，未声明许可（仅用于学术研究，见第 8 节） |
| `imagenet`：ImageNet-1k 类别 n03793489（mouse, computer mouse） | 1044 | 1228 | 自动标注（YOLO26m + YOLO26s，规则见第 3 节） | ImageNet Terms of Access（非商业研究/教学） |
| `wikimedia`：Wikimedia Commons `Category:Computer mice` 分类树及多语言/品牌检索得到的实拍照片 | 698 | 773 | 自动标注（YOLO26m + YOLO26s，规则见第 3 节） | 逐文件 CC 许可记录在 manifest 的 `license` 列（CC BY-SA 4.0 / CC BY 2.0 / CC BY-SA 3.0 / CC0 等） |
| `project_local`：项目已有数据集（Batch3 / UserLabeledV2 / Preview*）中与上述来源不重复的鼠标图 | 50 | 50 | 人工标注框（项目自采/用户提供） | 仅用于本项目 |
| **合计** | **5212** | **6094** | 人工 GT 4093 框（67.2%）/ 自动标注 2001 框（32.8%） | — |

- 来源顺序即合并去重优先级（COCO > Open Images > Kaggle mouse-book > DeskDataset > ImageNet > Wikimedia > 项目已有图）。
- 所有图片均为真实拍摄照片（非渲染图、非商品白底图为主；ImageNet 中少量棚拍/白底照片亦为真实照片）。角度覆盖俯视、斜侧视、正侧视、手持使用、多鼠标同框等。

---

## 3. 自动标注与质检规则（ImageNet / Wikimedia 来源）

自动标注仅用于本身不带框、但类别已知包含“计算机鼠标”的图片（ImageNet 鼠标类、Commons 鼠标实拍），全部由本机 `weights/yolo26m.pt` 与 `weights/yolo26s.pt`（COCO 80 类，class 64 = mouse）推理得到：

1. **双模型推理**：`imgsz=640`，`conf=0.15`，`iou=0.6`，`classes=[64]`。
2. **保留规则**：主模型 YOLO26m 置信度 ≥ 0.50 的框全部保留；对 YOLO26s 置信度 ≥ 0.55 且与已保留框 IoU < 0.3 的框（主要补检同一画面中漏检的第二/第三只鼠标）追加保留。
3. **框有效性过滤**：最小边 ≥ 12 px、框面积占整图 ≥ 0.3%；贴图像边缘的框仅当面积 ≥ 0.4% 且两边 ≥ 24 px 时保留（过滤被裁掉大半的窄条）。
4. **图像级过滤**：短边 < 200 px 的图不纳入；合并前用 SHA-256 去精确重复。
5. **人工目检复核**：对高置信度、中置信度（0.35–0.7）、s-only 追加框、贴边框分别生成 48 格缩略图联系表逐张查看，据此确定上述阈值；最终数据集再按来源混合抽样 64 张复核框的紧贴度与漏检情况。

人工 GT 来源（COCO / Open Images / Kaggle mouse-book / DeskDataset / 项目已有图）沿用原始人工框，只做格式与有效性处理：裁剪到图像范围；最小边 < 6 px 或面积占比 < 0.05% 的框剔除；Open Images 排除 `IsGroupOf / IsDepiction / IsInside / IsTruncated` 及 `Confidence < 0.8` 的框；剔除后无框的图片不纳入。

---

## 4. 去重与数据集划分（按近重复组划分，防泄漏）

1. **精确重复**：按文件 SHA-256 去重（跨来源保留优先级更高的一份），去掉 230 张（主要是 LVIS/COCO 重叠图及跨来源转载图）。
2. **近重复**：64 位 dHash，汉明距离 ≤ 4 的图像聚为一簇（共 120 簇，含同机位连拍、同一鼠标微移角度等）。**簇内图片全部保留但归入同一 `group`**（`manifest.csv` 的 `group` 列、`Sources/split.jsonl` 的 `group` 字段），划分时整组进入同一 split，保证相邻视角/连拍不跨 train/val/test。
3. **划分**：按组分层 70% / 15% / 15%（随机种子 20261226，按组的主来源分层），每组只进入一个 split。`train.py` full 模式的 `verify_source_groups` 可直接通过（同组不跨集、SHA 不重复）。

| split | 图像数 | 框数 | 说明 |
|---|---|---|---|
| train | 3633 | 4250 | 各来源均覆盖：coco 1321 / openimages 408 / kaggle_mousebook 417 / deskdataset 241 / imagenet 735 / wikimedia 491 / project_local 20 |
| val | 797 | 936 | coco 283 / openimages 85 / kaggle_mousebook 103 / deskdataset 53 / imagenet 154 / wikimedia 104 / project_local 15 |
| test | 782 | 908 | coco 283 / openimages 86 / kaggle_mousebook 88 / deskdataset 52 / imagenet 155 / wikimedia 103 / project_local 15 |
| **合计** | **5212** | **6094** | — |

---

## 5. 目录结构与文件格式

```text
data/processed/Mouse/
├── images/
│   ├── train/  mouse_000001.jpg ...   (3633 张)
│   ├── val/    ...                    (797 张)
│   └── test/   ...                    (782 张)
├── labels/
│   ├── train/  mouse_000001.txt ...   (3633 个)
│   ├── val/    ...                    (797 个)
│   └── test/   ...                    (782 个)
├── annotated/                          # 带框预览图（红框 + "mouse"），仅用于复核，不参与训练
│   ├── train/  mouse_000001.jpg ...
│   ├── val/    ...
│   └── test/   ...
├── Sources/
│   └── split.jsonl                     # 逐图：dataset_file/split/group/sha256/source/source_id/width/height/boxes/label_method
├── manifest.csv                        # 逐框：filename/split/class_id/class_name/source/source_id/source_url/page_url/license/author/label_method/conf/x1,y1,x2,y2/img_w,img_h/box_w,box_h/sha256/dhash/group
└── sources.csv                         # 各来源图像数/框数/各 split 分布/许可/链接
```

YOLO TXT 每行 5 列：`class_id center_x center_y width height`，坐标按图像宽高归一化到 0–1，保留 6 位小数；本数据集 `class_id` 恒为 `1`；多鼠标图片每只鼠标一行。示例：

```text
1 0.232860 0.975880 0.072160 0.047280
```

`configs/DataMouse.yaml`（5 类名称与 `configs/Data.yaml` 保持一致）：

```yaml
path: ../data/processed/Mouse
train: images/train
val: images/val
test: images/test
nc: 5
names:
  0: laptop
  1: mouse
  2: receiver_free
  3: usb_port
  4: receiver_inserted
```

---

## 6. 数量与校验结果

| 项目 | 数量 | 说明 |
|---|---|---|
| 原始图像 `images/` | **5212** | 满足“至少 5000 多张”要求 |
| 标注文件 `labels/` | **5212** | 与原图一一对应（1:1），全部为类别 1 |
| 标注预览图 `annotated/` | **5212** | 原图 + 标注图共 10424 张 |
| 标注框总数 | **6094** | 单图 1 框 4605 张、2 框 438 张、3 框 132 张、4 框 14 张、5 框 10 张、6 框 4 张、7 框 3 张、9 框 1 张、11 框 3 张、12 框 2 张 |
| 文件总数 | 15636 | 5212×3 + `manifest.csv` + `sources.csv` + `Sources/split.jsonl` |
| 磁盘占用 | 约 1.7 GB | `images/` + `annotated/` 均为 JPEG |

- 自动校验（脚本逐项检查，**错误 0 条**）：`images/labels/annotated` 三处文件名集合完全一致；每个 TXT 为 5 列、`class_id=1`、归一化坐标均在 [0,1]、宽高 > 0、框四角不越界；`manifest.csv` 行数 = 框数 6094 且逐框像素坐标与 TXT 归一化坐标一致（误差 < 0.05 px）；`Sources/split.jsonl` 覆盖全部 5212 张、SHA-256 无重复、同组不跨 split。
- 目标尺度：框最小边（像素）p5/p25/p50/p75/p95 = 13.9 / 35.5 / 96.2 / 203.5 / 462.3 px；框面积占比 p5/p25/p50/p75/p95 = 0.13% / 0.61% / 3.28% / 17.3% / 50.1%，覆盖近景大目标与远景小目标。
- 目检：对每个来源分别生成 48 格联系表复核（COCO / Open Images / ImageNet / Wikimedia / Kaggle mouse-book / DeskDataset / 项目已有图），最终数据集再按来源混合抽样 64 张复核框的紧贴度与多目标覆盖情况。

---

## 7. 已评估但未采用的来源

- 组员的 `Computer-Mouse.v14i.yolo26.zip`（Roboflow 导出，约 642 MB）：传输中断且 Roboflow 站点需登录，无法获取。
- LVIS v1.0 `mouse_(computer_equipment)`：与 COCO 重叠后仅新增 53 张，目检发现部分框落在屏幕/杂物上（标注噪声），为保证质量未纳入。
- `tokakimiku/computer_mouse`（284 张，白底 3D 渲染风格、单一俯视角）、`AB498/computer_mouse_labeled`（100 张，商品图且存在多鼠标漏标）：不符合“真实场景、多角度”要求，未纳入。
- Kaggle `cubeai/mouse-detection-for-yolov8`（类别为“老鼠”）、`prithuanan/mouse-detection-dataset`（类别为屏幕鼠标指针 cursor）、`kingsrahul/object-detection-study-desk-items`（仅 4 张含鼠标）、`prithuanan` 等：类别不符或数量过少，未纳入。
- Openverse API 匿名检索限额耗尽（429）、Roboflow Universe 被 Cloudflare 验证拦截，未使用。

---

## 8. 已知局限与使用建议

1. **自动标注占比**：ImageNet 与 Wikimedia 两个来源共 2001 框（32.8%）为 YOLO26m/s 自动标注 + 阈值过滤 + 抽样目检，未逐框人工修正；用于课程项目训练可行，若用于正式产品请对这些框再做一轮人工复核（可用 `annotated/` 预览图快速检查）。
2. **许可说明**：`kaggle_mousebook`（608 张）与 `deskdataset`（346 张）原数据集未声明许可，`manifest.csv` 已如实记录；`imagenet` 为 ImageNet 非商业研究条款；Wikimedia 逐文件 CC 许可已记录。若需要更严格的许可合规，可只保留 `coco` + `openimages` + `wikimedia` 三个来源（约 3164 张），或替换上述两个来源。
3. **近重复组**：120 个近重复簇（连拍/相邻视角）保留在同一 split 内，避免泄漏；若希望进一步降低冗余，可按 `group` 每簇只取 1 张（约 5092 张，仍 > 5000）。
4. **小目标**：COCO / Open Images 中约 5% 的框最小边 < 14 px（远景鼠标），训练时建议 `imgsz=640` 或更高；如主要关注桌面近景，可在 `manifest.csv` 按 `box_w/box_h` 过滤。
5. **背景干扰**：ImageNet / Wikimedia 部分图片为商品包装上的鼠标图案或画面中其他物体较多，仅标注了真实鼠标/检测到的鼠标；`annotated/` 预览图可用于抽检。
6. **训练用法**：`yolo detect train data=configs/DataMouse.yaml ...` 或 `python train.py --mode full --data configs/DataMouse.yaml`；与其它类别数据集合并时，保持 `images/labels/{train,val,test}` 结构与类别 ID 0–4 不变即可。
