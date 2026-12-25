# USB 专项网图补采

## 本次实收

新增三幅许可可查的实拍，三组独立来源。已检查文件解码、SHA-256、框边界及与现有两批图片的近似重复。候选记录放在 `data/processed/Sources/web_supplement.jsonl`，原图在 `data/raw/SpecialtyWeb`，标注核查图在 `data/processed/Preview/WebSupplement`。原先 COCO 的训练、验证、测试划分均保留。

| 样本 | 用途 | 作者和许可 |
| --- | --- | --- |
| [Acer Swift 3 右后侧](https://commons.wikimedia.org/wiki/File:Acer_Swift_3_rear-right_edge.jpg) | 笔记本及右侧空 USB-A。复制并裁切上部模糊背景，原图保留 | Bobulous（Robert Downes），[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [罗技 M235 接收器](https://commons.wikimedia.org/wiki/File:Logitech_Unifying_Receiver,_Logitech_Wireless_Mouse_M235.jpg) | 一个未插接接收器的特写；后景失焦 | Malcolm Koo，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Dell XPS M1710 右侧](https://commons.wikimedia.org/wiki/File:Dell-xps-m1710-ports-right.jpg) | 笔记本与接口误检对照。画面中的矩形小接口由手册确认是 IEEE 1394 | Shelby Jueden，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，[戴尔手册](https://dl.dell.com/manuals/all-products/esuprt_laptop/esuprt_xps_laptop/xps-m1710_owner%27s%20manual_en-us.pdf#page=21) |

本次新增计数为 `receiver_free=1`、`usb_port=1`、`receiver_inserted=0`。还没有足够的成组样本支持五类训练和独立评估。下载原图时 Wikimedia 返回 HTTP 429。以下页面已核实许可，原图尚未收到。

- [MacBook Air 右侧空口](https://commons.wikimedia.org/wiki/File:MacBook_Air_13-inch,_SD_card_slot,_USB_3.0_port,_Thunderbolt_port.jpg)，Malcolm Koo 标注可用 CC BY 4.0。
- [Logitech VX Nano 尺寸对照](https://commons.wikimedia.org/wiki/File:LogitechVXNanomouseSizeComparison.jpg)，CmdAltDel，CC BY-SA 3.0。原照与裁切版仅算同一组。
- [Microsoft Arc Mouse](https://commons.wikimedia.org/wiki/File:MS-Arc-Mouse.jpg)，Evan-Amos 声明公有领域。图中接收器位于鼠标的收纳位置。
- [Logitech V550 展会图](https://commons.wikimedia.org/wiki/File:Flickr_-_nDevilTV_-_ndevil_garage_sale.jpg)，Balazs Gal，CC BY 2.0。接收器细节仍待读原图。
- [George Hodan 无线鼠标图](https://commons.wikimedia.org/wiki/File:Computer_mice.jpg)，CC0。具体接收器是否可辨认待看原图。

## 检索线索与入库判断

- **已完全插接的直接图像证据**：罗技官方店商品图可看到 Unifying 接收器贴合笔记本接口。Yahoo! Shopping 等经销页面有近似图，应按同一营销图组去重。没有核实到可用于本项目训练的许可，页面只用于图片状态和取景参考。 [罗技官方商品页](https://store.logitech.tw/products/unifying-%E8%BF%B7%E4%BD%A0%E5%9E%8Busb%E7%84%A1%E7%B7%9A%E6%8E%A5%E5%8F%97%E5%99%A8)
- **中文平台**：百度经验、抖音及 B 站可找到 USB 接收器安装、连接或者配对的公开内容。没有确认具体帧是笔记本右侧完全插接，也没有确认训练许可。闲鱼和小红书通过站点限定公开检索，未核实符合要求且许可清晰的直达内容。 [百度经验](https://jingyan.baidu.com/article/3ea5148931146712e71bba3a.html) · [抖音](https://www.douyin.com/shipin/7302877546603874331) · [B 站雷柏教程](https://www.bilibili.com/video/BV1pR4y1J7R7/)
- **端口数据集**：Laptop-Ports 公示 CC BY 4.0，项目页显示 102 张图片，v2 版显示 244 张，因此不能把版本图量当作独立原图数。PC Ports 和 Computer Ports 也公示 CC BY 4.0。当前只核实项目公开页，未获得可审核分组的原版标注导出。后续从官方入口导出后，还要核实是否为笔记本右侧，并补齐同图中项目所需的其它类别。 [Laptop-Ports](https://universe.roboflow.com/yl-qvm05/laptop-ports) · [PC Ports](https://universe.roboflow.com/ports-gmmmp/pc-ports) · [Computer Ports](https://universe.roboflow.com/xa-aidl/computer-ports)

## DeepSeek 使用记录

OpenCode 的 trae-engine 路由拒绝本次调用。已配置的 trae-api 路由运行了指定的 DeepSeek V4.1 Flash 1214。它报告没有网页搜索工具，所以由当前会话独立检索，并把公开来源事实交由同一模型辅助审核分类和许可。具体框、对照和授权由页面与实际图像核查。没有访问账号、申请付费购买或绕过站点限制。摄像头验证暂停。
