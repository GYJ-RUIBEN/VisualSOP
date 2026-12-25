# VisualSOP 交接

第一步阅读 AGENTS、PROJECT_SPEC、ARCHITECTURE、TASKS、PROGRESS 和 TEST_REPORT。PyCharm 项目是 E:\VisualSOP，CVENV 是 D:\develop\envs\CVENV\python.exe。所有训练均 batch=1、workers=0。主程序使用现有 YOLO26s 权重回退预览。首个权重不得替换正式权重。

当前三种 USB 类缺少覆盖，先导只学习 laptop 和 mouse。现有三幅已框审的专项图片留在陌生探查集合，评估不能据此计算五类指标。后续应优先采集同一工位不同设备的 USB 状态，多批分组，重复对位标定。用 Docs/数据采集.md 录入新版本，先冒烟，提交明确的独立评估版，再按 Docs/现场验收.md 运行。如现有相机不可用，接外接相机并修改 Camera.yaml 中设备号。现场试运行采用 commissioning_mode，证据与正式库隔离。

OpenCode v2.6.4 和 Claude Code 2.1.334 命令可用。OpenCode 列表包含 `alibaba-cn/deepseek-v4.1-flash-1214`、`alibaba/deepseek-v4.1-flash-1214`、`trae-api/deepseek-v4.1-flash-1214`、`trae-engine/deepseek-v4.1-flash-1214` 等路由。只验证了列出标识，没有测试推理、计费或 API 登录。模型接续锁定用户指定的 DeepSeek V4.1 Flash 1214，避免把 R1 当作备用。
