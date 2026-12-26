# VisualSOP 测试报告

## 本机硬件与训练

| 项目 | 已观察结果 |
| --- | --- |
| CUDA | RTX 3070 Laptop GPU 8 GiB，CUDA 12.4，实际 CUDA 张量及官方 YOLO26s 权重推理通过 |
| 320 冒烟 | 1 epoch，41 张训练图及 8 张验证图，成功写出 best.pt |
| 640 先导 | 3 epochs，batch=1、workers=0、cache=false，成功写出 best.pt |
| 训练保护采样 | 640 先导日志采得 45–47 °C，整卡最高采样显存 1788 MiB，最低采样可用物理内存 4689 MiB。该组值是间隔采样 |
| 单图推理基准 | 25 次热身后采样，640，平均 21.39 ms，P95 32.39 ms，推理 46.75 FPS。PyTorch 峰值分配 99.84 MiB、保留 116 MiB |
| 实时工位 FPS | 尚未实测 |

## 视觉模型的留出集

57 张 COCO 图片中训练 41 张、验证 8 张、测试 8 张。测试 12 个实例，分别为 8 台笔记本、4 个鼠标。本测试是项目划分内的留出集，图像仅来自 COCO，不能衡量陌生工位或三类 USB 目标。

| 类别 | Precision | Recall | F1 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两类宏平均 | 0.239 | 0.375 | 0.252 | 0.315 | 0.200 |
| laptop | 0.341 | 0.250 | 0.289 | 0.267 | 0.112 |
| mouse | 0.137 | 0.500 | 0.215 | 0.362 | 0.289 |
| receiver_free | — | — | — | — | — |
| usb_port | — | — | — | — | — |
| receiver_inserted | — | — | — | — | — |

评估文件在 `reports/evaluate/20261225_111456_810522`，含 metrics.json、混淆矩阵、PR 曲线、误检漏检前后对照、损失曲线和未签署的验收模板。先导权重在 `runs/pilot_20261225_111418_331401/fit/weights/best.pt`，不用于放行。

## 软件、预测及工位

- 15 个自动化测试通过。新增两项检查检测入口的类别覆盖和 NMS IoU 阈值。测试覆盖蓝框、绿色指针、屏幕和桌面标定、800/1600 理论输入、边缘、丢帧、采点跳过、反向、错序、复检、统计、连续产品、重启、图片归档失败及 PASS 锁定。模拟用例与生产数据库隔离。
- app.py 和 pointer_test.py 在 PyQt6 下离屏启动退出成功。PointerTest 的 800 × 800 是离屏后端分辨率。真实显示器上的指针与工位响应未核验。
- 先导模型已预测 4 张独立 Wikimedia 图，原图、标注图、置信度和耗时保存于 `outputs/predict/image_20261225_111510_997660`。
- 将陌生实拍静态图合并为短 AVI 后，验证了 8 帧的逐帧读写和预测保存。该文件只验证视频管线格式，没有真实运动或插接序列。
- 摄像头索引 0 经 DirectShow 与 Media Foundation 探测均无法打开。Windows 未枚举到 present 的 Camera 或 Image 设备。真实摄像头验证、工位标定精度、真实鼠标 DPI、现场 FPS、三类 USB 的漏检及误判率仍无结果。

## 检测入口排查（2026-12-25 晚）

用户反馈检测不出任何目标。复现与取证结果如下。

| 检查项 | 实测结果 |
| --- | --- |
| 推理线程日志 | `runs/logs/station.log` 16:06 两次记录 `weights/yolo26s.pt` 不是可加载 checkpoint（UnpicklingError: invalid load key），线程在建模型阶段即退出 |
| 权重当前状态 | 三个权重 zip 校验无损坏条目；`yolo26s.pt` 与 `yolo26m.pt` 均为 COCO 八十类，`preview_v1.pt` 为项目五类 |
| 权重路径 | 16:15 前的 `weights/yolo26s.pt` 已损坏，现重新下载后可加载。`configs/Camera.yaml` 原指向不存在的 `weights/best.pt`，静默回退到 COCO 权重 |
| 类别配置 | 旧预览清单只启用 laptop 和 mouse，三类 USB 在界面上不可能出现 |
| 用户实拍 30 张 | 旧入口：接收器特写 15 张全部空白。新入口：笔记本和鼠标 10 张有框，三类 USB 最高 receiver_free 0.058，0 张命中 |
| 阈值影响 | `preview_v1.pt` 在用户实拍上把 conf 降到 0.01 仍只有 0.058 的 receiver_free，低于可用阈值，故不是阈值问题 |
| 独立测试图 16 张 | 新入口在 `cmdaltdel-logitech-vx-nano` 上给出 receiver_free 0.29 与 0.24，说明五类显示链路已通 |

工作台用假摄像头复跑三种权重配置：配置权重存在时正常出帧；权重缺失时回退五类预览权重并出帧；误配 COCO 权重时给出“权重不可用：类别不是项目五类”的明确提示。

补训受内存限制：`train.py --mode smoke --data configs/DataUserLabeledV2.yaml` 已启动并在首个批次后被资源保护终止，`minimum_running_ram_mib` 为 2560 MiB，而本机当前可用物理内存约 2.2–2.4 GiB（PyCharm 占约 2.5 GiB）。关闭占用后可用
`python -B train.py --mode pilot --data configs/DataUserLabeledV2.yaml` 继续。



## 证据位置

`runs/logs/train-smoke.log` · `runs/logs/train-pilot.log` · `runs/logs/evaluate-pilot.log` · `runs/logs/predict-pilot.log` · `runs/logs/benchmark-pilot.log` · `runs/logs/software-tests.log` · `runs/logs/qt-main-check.log` · `runs/logs/qt-pointer-check.log` · `runs/logs/camera-check.log` · `runs/logs/station.log`。

## 本地补充标注 V2 数据检查

113 / 15 / 16 的划分通过图片可解码、五类标准 YOLO 框、一图一标签、原图哈希与组级隔离检查。已有 val 和 test 的图片和标签与上一版逐字节相同。加工阶段没有运行 GPU 训练或模型评估。

## 第三批单模型回归与目录迁移

16 项自动化测试全部通过。app.py、app.py --preview 和 pointer_test.py 离屏自检通过。predict.py 成功处理单图及 3 帧格式测试视频。训练入口参数解析、数据完整性和三张增强预览检查通过。8 轮训练在迁移前完成，迁移后使用相同 SHA-256 前缀 04eacb2963e1 的 best.pt 复跑验证与测试。

| 集合 | 图片数 | mAP50 | mAP50–95 | 迁移后报告 |
| --- | ---: | ---: | ---: | --- |
| 验证 | 16 | 0.4974 | 0.3372 | [指标](evaluate/20261225_180035_528438/metrics.json) |
| 测试 | 17 | 0.1381 | 0.0800 | [指标](evaluate/20261225_180113_531662/metrics.json) |

实机集成摄像头返回 1280 × 720。工作台线程检查 12 个快照，第 6 和第 12 个各报告一个候选目标，未确认实物类别和框位置。用隔离库检查，未产生质检结论。正式库 integrity_check 通过，现有照片记录为 0。实际工位仍需重新验收。详见 runs/logs/layout-camera.log 和 runs/logs/layout-tests.log。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

18 项自动化测试通过。用户截图画面区域缩放至 1280 × 720 后通过工作台线程和离屏窗口回放，蓝框与屏幕标记均未完整检出，S00 显示执行中并提示原因。停止后清除旧画面。模拟框测试排除了无电脑位置支持的衣物误框。回放未复现原始 0.33 分数，遮挡鼠标仍漏检。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。 20 项软件测试通过。第二张工位截图分别以 960、1280、1678、1920 像素宽和 JPEG 85 压缩副本做 8 组静态回放，均通过 S00 并定位绿色指针。1280 宽静态帧经实际 YOLO26s 重复推理进入 S01，左侧鼠标漏检。截图带上版叠加框。新一轮摄像头读取 5 秒内未返回帧，未完成现场验证。

## 五类统一数据与训练验证（2026-12-26）

- 数据校验：`tools.check.dataset_stats` 对 `data/processed/Unified` 校验通过（图片/标签一一对应、5 列归一化框、class 0..4、`Sources/split.jsonl` 原图哈希唯一且同组不跨 split）；`image_shortfalls` 返回 train/val/test 均为空。
  - train 15852（laptop 1600 / mouse 8261 / receiver_free 889 / usb_port 2700 / receiver_inserted 2875 张含该类图）
  - val 2481（200 / 1376 / 320 / 150 / 493）
  - test 2436（200 / 1321 / 325 / 150 / 484）
- 数据修正：usb_port 标签 0→3；receiver_free 2148 张无标签 → SAM2.1-t 补标 1534 张 class 2（v1 1182 / v2 352，边界/面积/木色/清晰度 QC + 抽样目检，100 帧时间块分组防泄漏）；Roboflow mouse 标签 0→1、34 行越界框裁剪、按基名重组防增强跨 split 泄漏、文件重命名规避 Windows 260 字符限制；Mouse 与 Unified 重复图 575 张合并标签不重复入库。
- 训练：full4（`runs/full4_20261226_022407`，四类重点，mouse 留空，12 轮有效）→ full5（`runs/full5_20261226_083917`，五类全量续训 4 轮，imgsz 640、batch 8、workers 0、cache false）。训练进程受内存波动中断时由 last.pt 自动续训；最终 `BEST=runs/full5_20261226_083917/fit/weights/best.pt`。
- 评估（`evaluate.py`，batch=1/workers=0）：
  - full4 val `reports/evaluate/20261226_034950_224175`：mAP50 0.6100 / mAP50-95 0.4535；laptop 0.759、receiver_free 0.738、usb_port 0.430、receiver_inserted 0.512。
  - full4 test `reports/evaluate/20261226_035146_057964`：mAP50 0.6295 / mAP50-95 0.4536；laptop 0.822、receiver_free 0.998、usb_port 0.385、receiver_inserted 0.313。
  - full5 val（训练最终表）：mAP50 0.616 / mAP50-95 0.468；laptop 0.529、mouse 0.924、receiver_free 0.722、usb_port 0.405、receiver_inserted 0.499。
  - full5 test `reports/evaluate/20261226_091608_576652`：P 0.7191 / R 0.6574 / mAP50 0.6185 / mAP50-95 0.4560；laptop 0.578、mouse 0.918、receiver_free 1.000、usb_port 0.339、receiver_inserted 0.258。
- 定性检查：test 随机抽样预测中 receiver_free 8/8 命中、laptop 6/8、usb_port 3/8、receiver_inserted 0/8（新场景被标为 receiver_free）；详见 `C:\Users\gyj\AppData\Local\Temp\vsop_work\test_vis` 下四张对照图（中间产物）。
- 摄像头：camera 0 可打开（640×480），新权重 640 输入 76 帧平均 27.3 ms（约 36.6 FPS）；镜头当前对着天花板，实物测评由用户完成。
- 软件回归：`python -B -m unittest tests.test_core` 20 项全部通过；`predict.py image` 单图推理冒烟通过。


## 12 月 26 日插接专项复测

**未通过，禁止自动放行。** 用 full5 的 best.pt 继续训练 YOLO26s，候选为 runs/focus_20261226_100741_844442/fit/weights/best.pt，未改 Camera.yaml。640、batch 8、workers 0、AMP、冻结前 10 层、AdamW，6 轮约 201 秒。每轮约 33.5 秒。基线与候选分别加载。软件回归 22 项通过，未进行现场摄像头验收。

### 数据与适用范围

原包 4 组共 2531 张图，无已标框。保留 JPG 和六段视频于 data/raw/Dec26。用人工选点、模板匹配和拼图检查生成局部矩形，未运行 X-AnyLabeling。通过感知哈希筛选，V1/V2 提供 83 张插接中线正例，前四段视频提供 47 张半插局部负例。半插不标 2 或 4，空 TXT 仅针对无其他适用目标的裁片。原始坐标及来源见 data/processed/Focus26/Sources/split.jsonl。配合旧训练集分层抽选 1140 张，合计 1270 张，未批量标完原包。抽检结果见 labels.jpg。

原验证集取 300 张用于选权重，原测试集 2436 张保持原划分。相对专项训练图发现 1/3 张验证/测试疑似近重复；再与历史 15852 张训练图比较，完整旧验证/测试共 348/342 张疑似近重复。clean 表示减去历史感知哈希距离不超过 4 的图，剩下验证子集 282、测试 2094。筛查无法证明设备独立，验证子集参与过选权重，旧测试集已有历史评估。历史清单只记录部分来源，不能视作全新设备盲测。

| 版本 | 集合 | laptop | mouse | 未插 | USB | 插好 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | test_original | 0.5785 | 0.9177 | 1.0000 | 0.3404 | 0.2577 | 0.6189 | 0.4561 |
| baseline | clean_test_640 | 0.5879 | 0.8998 | 1.0000 | 0.3404 | 0.2585 | 0.6173 | 0.4530 |
| baseline | clean_val_640 | 0.6936 | 0.9150 | 0.7100 | 0.4559 | 0.4970 | 0.6543 | 0.4896 |
| candidate | test_original | 0.5404 | 0.9218 | 1.0000 | 0.4904 | 0.4586 | 0.6822 | 0.5181 |
| candidate | clean_test_640 | 0.5573 | 0.9041 | 1.0000 | 0.4909 | 0.4596 | 0.6824 | 0.5159 |
| candidate | clean_val_640 | 0.6924 | 0.9114 | 0.7166 | 0.4601 | 0.6284 | 0.6818 | 0.5433 |
| candidate | clean_val_960 | 0.6166 | 0.8931 | 0.7427 | 0.4585 | 0.6364 | 0.6695 | 0.5012 |

各类为 AP50。每类 P、R、F1 见对应 JSON。test_original 使用 640。分辨率试验限于验证集，960 未提高总体指标。

### 留出序列

用 Camera 的 0.25 阈值逐帧全图检测。V3/V4 共 13 个片段、307 张留出 JPG，按连接区域 IoU ≥ 0.5 匹配，基线命中 125，候选 190，最长连续失败 31 → 22 张。原包经过抽帧去重，序列长度不能换算成摄像头时间。另两段视频全量解码，含遮挡和离开画面的帧，以任意位置报出类别 4 计误报帧。基线 462/1197，候选 485/1197，其中 305/387 与 180/810，最长 89 帧。此为检测误报，不等于整机放行率。不同视频可能共用设备。大部分新增正例是浅色笔记本，半插负例是深色笔记本，应在同一设备和相同构图下配对拍摄未插、半插、完全插入，另留整台陌生设备验证。

### 增强和来源

训练时随机 HSV 0.01/0.30/0.30，日志还记录了 Blur、MedianBlur、ToGray、CLAHE 各 1% 概率。未做随机几何变换、拼接、混合及翻转。augmentation.jpg 每行左一为原图缩放，右三列为相同 HSV 配置重新抽样的示例。验证和测试未增强。candidate/errors.jpg 上方红框为半插视频误报，下方绿色为连接区域参考框，红框为预测。训练与复核日志在 runs/logs 下的 focus26、verify26、compare26、clean26。

魔搭未查到可确认匹配的半插标签。Hugging Face 的 choiwoong/wrist-usb-port-swap-test、AivexRoboticsGroup/omy_f3m_left_usb-insertion-air 两段样片为机械夹具场景，未纳入训练。数据卡及许可见 data/raw/Dec26/hf_sources.json，预览见 web26.jpg。Roboflow 访问返回 403，未绕过限制。
