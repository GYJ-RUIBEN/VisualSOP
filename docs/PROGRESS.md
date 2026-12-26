# 当前开发进度

- 权限已由用户切到完全访问。E 盘可正常创建项目、运行终端。本项目不依赖改变 Windows 沙盒初始化设置。
- 正式任务书已从本对话保存至 PROJECT_SPEC.md。项目源码与文档、数据、环境缓存及结果位于 E:\VisualSOP。
- 原有 CVENV 以 Python 3.10.12、torch 2.6.0+cu124 和 Ultralytics 8.4.253 完成官方权重推理、冒烟和先导训练。PyQt6 6.12.2 安装到 .cache/python。
- 先导组已停止运行并生成权重。接下来要完成三种 USB 类的现场数据采集与独立验收。软件可离屏启动，现场摄像头没有可用设备。
- 至本记录时只执行本地 GPU 训练与文档开发，没有发起外部付费模型请求。

- 专项网图补采已归档三幅实拍及作者许可。新增一个未插接接收器、一个右侧 USB-A 口及一幅 IEEE 1394 对照图。完全插接实拍已找到网页线索，训练许可仍缺。按用户要求暂停摄像头验证。见 docs/USB专项网图补采.md。

## TRAE 多平台采集

在 TRAE CN 添加本地 VisualSOP 项目，使用界面选中的 DeepSeek V4.1 Flash 1214 启动独立网页采集。每类按去重后的 train 80 张、val 18 张、test 18 张作为下限。本地 train.py 的 full 模式已接入这一检查，试验模式及既有 COCO 划分保留。

首轮 TRAE 应用任务确实执行了网页搜索和 Commons、Openverse 元数据采集。启动指令和原始候选快照保存在 .cache/TraeWeb。TRAE 的临时脚本和中间结果最初由应用写在 Windows 临时目录，已有快照备份到 E 盘。待 TRAE 写入 data/raw/TraeWeb 与 data/processed/Sources/TraeWeb 后，再审核其下载结果。

从该任务的 Openverse 候选中，复查 Flickr 原始页面许可并保存五张实拍。四张已框审，覆盖两个完全插接接收器、一个未插接接收器、三只鼠标及两台笔记本。第五张待确认配套关系。资料在 data/processed/Sources/trae_openverse_reviewed.jsonl 与 data/raw/TraeOpenverseReview。尚未并入三个独立集合。

## 检测入口修复

用户反馈检测不出任何目标。取证到三层原因：`weights/yolo26s.pt` 曾损坏导致工作台推理线程 16:06 两次在建模型阶段退出；`Camera.yaml` 指向不存在的 `weights/best.pt` 后静默回退到 COCO 八十类，只可能出笔记本和鼠标；离线预览清单只启用这两类，三类 USB 在界面上不可能出现。

修改：工作台只接受五类权重，权重缺失时回退 `weights/preview_v2.pt` 或 `preview_v1.pt`，类别不符直接显示原因；`configs/Camera.yaml` 的权重改为实际存在的五类预览权重并增加 `iou`；`Vision/Detector.py` 与 `Vision/PreviewDetector.py` 支持可配置的置信度和 NMS IoU；离线预览改读 `configs/Preview.yaml`，同时挂笔记本鼠标检测器和三类 USB 检测器，未检出时写明类别与阈值。两项新测试守住五类覆盖与阈值校验。

仍缺：`preview_v1.pt` 在用户 30 张实拍上三类 USB 最高置信度 0.058，0 张命中，需用 `data/processed/UserLabeledV2` 补训。补训被内存保护拦下，当前可用物理内存约 2.2–2.4 GiB，门槛 2560 MiB，需先关闭占用内存的程序。

## 初版离线发布

本轮复核 TRAE 原图、SHA-256、来源及标签，纠正两个接口框并隔离两张需复审的图片。归并已有数据原分组后形成 67 张训练、15 张验证和 16 张独立测试。416 分辨率、batch=1、workers=0、cache=false 的 8 轮 YOLO26s 先导训练完成，验证和独立测试评估完成。验证 mAP50 为 0.208，测试 mAP50 为 0.199，测试中各一张的 USB 口与完全插入接收器未检出。预览权重、报告和入口已落盘，参见 docs/PreviewV1.md。

## 离线检测复核版

逐张复跑同一份 16 图回归集，复现旧版的类别和框错误。在锁定测试回归前，先在验证集比较官方 YOLO26s、YOLO26m 与初版两种分辨率。离线版改用 YOLO26m 640 识别笔记本和鼠标，回归中这两类正确框从 5/19 提升至 17/19，误框从 7 个降至 6 个。训练期定向裁切和推理端分块均做了实测，三种 USB 目标仍不足以可靠自动显示。当前复核预览保留早期权重及各次数字、失败图和对照图。

## 本地补充标注 V2

已复核并导入 46 张用户提供的补充图。形成 113 / 15 / 16 的数据集，原有验证及测试图、标签逐字节核对一致。本轮按用户要求只标注，训练暂停。详细记录见 docs/本地补充数据标注V2.md。

## 目录重构与第三批试验

当前使用五个根入口、五个 src 文件和统一 YOLO26s 五类权重。第三批 168/16/17 张，已完成 8 轮先导和迁移回归。USB 召回不足，正式验收待完成。见 docs/Batch3.md。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。

## 鼠标（类别 1）数据集补齐

组员的 Computer-Mouse.v14i.yolo26.zip 传输中断未送达，本轮改为公开数据重组：COCO 2017 mouse、Open Images Computer mouse、Kaggle choemarco/mouse-book、HF hhh134/YOLO-DeskDataset 鼠标子集（以上人工 GT），ImageNet-1k 鼠标类与 Wikimedia Commons 鼠标实拍（YOLO26m+s 自动标注 + 阈值/抽样目检），加项目已有自采图去重后，形成 data/processed/Mouse：5212 张原图 / 5212 个 YOLO 标注 / 5212 张带框预览，6094 个框（class_id=1），train 3633 / val 797 / test 782。SHA-256 去精确重复、dHash 近重复按组划分防泄漏，自动校验 0 错误；配置 configs/DataMouse.yaml，详见 docs/Mouse数据集.md。未纳入 LVIS（框噪声）、tokakimiku/AB498（渲染/商品图）、cubeai（老鼠）与 prithuanan（指针）。

## 四类统一与五类补齐（2026-12-26）

### 1. 四类数据统一入库 `data/processed/Unified`（nc=5，names 0-4 不变）
- laptop：2000 张（1600/200/200），标签 class 0，原样并入。
- usb_port：3000 张（2700/150/150），标签首列由 0 改为 3（class 3）后并入。
- receiver_free：上传包 2148 张无任何 YOLO TXT（校验报告明确“缺少 2148 个”）。本轮用 SAM2.1-t 视频跟踪（逐段种子框 + 掩膜最大连通域紧致框 + 边界/面积/木色/清晰度 QC + 抽样放大目检）为其中 1534 张生成 class 2 标注（v1 1182、v2 352；源帧 720×1280）；按 100 帧连续时间块分组划分，同组不跨 split：train 889 / val 320 / test 325。
- receiver_inserted：沿用 `data/processed/ReceiverInserted` 3852 张（train 2875 / val 493 / test 484，去掉 2 张视频重复帧），标签 class 4。
- 统一目录 `images|labels/{train,val,test}` + `Sources/split.jsonl`（dataset_file/split/group/sha256，原图哈希唯一、同组不跨 split），`configs/DataUnified.yaml`；`tools/check.py` 的 `dataset_stats` 校验通过。此时仅 mouse 为空。

### 2. 两个 mouse 数据集合并（class 1）
- `data/processed/Mouse`（5212 张，标签已是 class 1，自带 split/group）：新增 4637 张；575 张与 Unified 中已有图（主要是 laptop 的 COCO 图）SHA-256 相同，将 mouse 框并入原图标签，不重复入库（其中 229 张原 split 不同，保留原图所在 split，避免同图跨集合）。
- `F:\dataset\Computer-Mouse.v14i.yolo26.zip`（Roboflow，train 4036 / valid 1151 / test 560，5747 张，标签 class 0）：解压校验后 class 0→1；34 行越界框按图像边界裁剪归一化；原文件名最长 230 字符超 Windows 路径限制，重命名为 `mouse_rf_XXXXXX.jpg`；内部 1 张重复图跳过；按 `.rf.` 前的原始基名重新分组（原 Roboflow 有 244 个基名的增强图跨 split），按基名 md5 稳定分配 80/10/10，防止增强泄漏；新增 5746 张。
- 合并后 Unified：**20769 张**，train 15852 / val 2481 / test 2436；各类图片数 train/val/test：laptop 1600/200/200、mouse 8261/1376/1321、receiver_free 889/320/325、usb_port 2700/150/150、receiver_inserted 2875/493/484；`image_shortfalls` 全部为空（五类均达 80/18/18 门槛），`split.jsonl` 分组与哈希校验通过。

### 3. 训练与评估
- 第一轮（四类重点、mouse 留空，nc=5）：YOLO26s 从 `weights/yolo26s.pt` 训练，imgsz 640、batch 8、workers 0、cache false、适度几何/HSV 增强；因本机内存波动训练进程多次中断，用自动续训循环从 last.pt 续跑至 12 轮，best=`runs/full4_20261226_022407/fit/weights/best.pt`。
- 第二轮（五类全量）：从上一 best 续训 4 轮（imgsz 640、batch 8、workers 0、cache false、mosaic 0、lr 自动），best=`runs/full5_20261226_083917/fit/weights/best.pt`，已写入 `configs/Camera.yaml`（imgsz 640）。
- 评估（`evaluate.py`，batch=1/workers=0）：
  - full4（四类）val `reports/evaluate/20261226_034950_224175`：overall P 0.6554 / R 0.6093 / mAP50 0.6100 / mAP50-95 0.4535；laptop 0.759、receiver_free 0.738、usb_port 0.430、receiver_inserted 0.512。
  - full4（四类）test `reports/evaluate/20261226_035146_057964`：overall P 0.7866 / R 0.5750 / mAP50 0.6295 / mAP50-95 0.4536；laptop 0.822、receiver_free 0.998、usb_port 0.385、receiver_inserted 0.313。
  - full5（五类）test `reports/evaluate/20261226_091608_576652`：overall P 0.7191 / R 0.6574 / mAP50 0.6185 / mAP50-95 0.4560；laptop 0.578、mouse 0.918、receiver_free 1.000、usb_port 0.339、receiver_inserted 0.258。
  - full5（五类）val（训练最终表）：overall P 0.649 / R 0.650 / mAP50 0.616 / mAP50-95 0.468；laptop 0.529、mouse 0.924、receiver_free 0.722、usb_port 0.405、receiver_inserted 0.499。
- 已知问题：usb_port 与 receiver_inserted 跨场景泛化弱；receiver_inserted 在新场景易被判成 receiver_free（测试样例中 8/8 被误判）；laptop 在续训后 mAP50 从 0.759 降至 0.529。
- 摄像头：本机 camera 0 可打开（640×480），新权重 640 输入约 36.6 FPS；当前镜头对着天花板，实物四类/五类实拍验证由用户自行完成（`python predict.py camera` 或工作台）。


## 12 月 26 日插接专项复测

Focus26 专项微调与逐帧复测完成，半插误报 485/1197，禁止部署。保留 full5 预览，正式工序未开启。新训练支持显式 batch 1/2/4/8。下一步采集同机同视角三种插接状态并按设备隔离。详见 reports/focus26/REPORT.md。
