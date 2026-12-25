# VisualSOP 交接

第一步阅读 AGENTS、PROJECT_SPEC、ARCHITECTURE、TASKS、PROGRESS 和 TEST_REPORT。PyCharm 项目是 E:\VisualSOP，CVENV 是 D:\develop\envs\CVENV\python.exe。所有训练均 batch=1、workers=0。工作台只接受五类权重：`Config/Camera.yaml` 当前指向 `Weights/preview_v1.pt`，权重缺失时依次回退 `Weights/preview_v2.pt`、`Weights/preview_v1.pt`，配到 COCO 等非五类权重会直接报错而不出框。正式权重验收后把 `weight` 改为 `Weights/best.pt`，首个正式权重不得被预览权重替换。离线预览读 `Config/Preview.yaml`，CVENV 下 `python -B PreviewV1.py` 启动。

补训仍待完成：`Dataset/UserLabeledV2` 已是 113 / 15 / 16，`python -B -m Train.Train --mode pilot --data Config/DataUserLabeledV2.yaml` 可产出五类权重，但本机可用物理内存只有约 2.2–2.4 GiB，冒烟已在首批次后被 `minimum_running_ram_mib` 2560 MiB 的保护终止。先关闭 PyCharm 等占用内存的程序再跑，不要为通过检查而下调保护阈值。任何补训结果都要用 `Text.Evaluate` 在 `Config/DataUserLabeledV2.yaml` 的 test 划分上评估，并记录三类 USB 的实测命中。

当前三种 USB 类缺少覆盖，先导只学习 laptop 和 mouse。现有三幅已框审的专项图片留在陌生探查集合，评估不能据此计算五类指标。后续应优先采集同一工位不同设备的 USB 状态，多批分组，重复对位标定。用 Docs/数据采集.md 录入新版本，先冒烟，提交明确的独立评估版，再按 Docs/现场验收.md 运行。如现有相机不可用，接外接相机并修改 Camera.yaml 中设备号。现场试运行采用 commissioning_mode，证据与正式库隔离。

OpenCode v2.6.4 和 Claude Code 2.1.334 命令可用。OpenCode 列表包含 `alibaba-cn/deepseek-v4.1-flash-1214`、`alibaba/deepseek-v4.1-flash-1214`、`trae-api/deepseek-v4.1-flash-1214`、`trae-engine/deepseek-v4.1-flash-1214` 等路由。只验证了列出标识，没有测试推理、计费或 API 登录。模型接续锁定用户指定的 DeepSeek V4.1 Flash 1214，避免把 R1 当作备用。

## 本地补充标注 V2

新数据入口是 Config/DataUserLabeledV2.yaml。Dataset/Sources/UserAnnotation 有 LabelMe、YOLO、逐图预览、审计清单和分布统计。新增 46 张全部固定在 train，其中 PDF 实拍共用一组，来源待核的 JPG 另作一组。用户要求先标注、暂缓训练。查看 Docs/本地补充数据标注V2.md 后再接续。
