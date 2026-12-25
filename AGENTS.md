# VisualSOP 开发规范

- 先读 PROJECT_SPEC.md、ARCHITECTURE.md、TASKS.md、PROGRESS.md、TEST_REPORT.md 和 HANDOVER.md。
- 新文件、GPU 权重、日志、原始集、证据、下载缓存和临时文件限定在 E:\VisualSOP。用 Project.py 管理相对路径和进程级设置。
- 现有 CVENV 已验证可执行 YOLO26s。PyQt 单独安装于 Cache/python。未经授权不变更现有解释器环境。
- 用户要求本机 batch=1、workers=0、cache=false。训练及验证均固定批量 1。先冒烟，再进行正式训练。阅读必要日志并保留真实资源记录。
- 类别 ID 固定为 laptop、mouse、receiver_free、usb_port、receiver_inserted。主张以真实数据、可核验来源、预先锁定的独立测试集为准。模糊和部分插入样本进入 pending。
- 核心 Python 源码使用中文文件说明和注释。配置集中管理，避免重复职责。关键工序要求真实同帧证据，PASS 必须先通过 S07 成功归档。
- 每完成重要阶段更新交接和测试记录，在本地 Git 留档。排除 API Key、个人配置、大数据、日志、证据和缓存。项目文件无需提交远端。
- 初始建议 GPT-6.2 Sol Medium。实际可用模型和配置须核验，按难度升级，备用 DeepSeek V4.1 Flash 1214。仅在需要时委派，并发最多两项，尽量保留约 50 额外积分。
