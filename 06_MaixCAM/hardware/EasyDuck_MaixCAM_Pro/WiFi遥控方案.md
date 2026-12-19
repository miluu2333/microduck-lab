# EasyDuck 手机 Wi-Fi 遥控方案

手机连到 MaixCAM Pro 所在的 Wi-Fi，在浏览器打开板端的 `8765` 端口。板端 Micro Duck App 将摇杆转换为步态速度指令，HD1910M 串口继续由板端步态进程负责。首版使用系统设置连接已有网络。

| 接口或器件 | 处理 |
|---|---|
| MaixCAM Pro 板载 Wi-Fi | 手机遥控和电脑 VLA 共用 |
| 原蓝牙插座 J11、UART2 串联位 R5 / R6 | 首板不贴，保留 PCB 焊盘和原网络名 |
| HD1910M 单线舵机接口及供电 | 通过该接口驱动舵机 |

2026 年 12 月 6 日，在 EasyDuck 在线工程页 `1f1beee7d10234d3` 设置三处不纳入 BOM，并将该页命名为「外接 ToF · UART2 预留 · 磁吸 USB 电源」。保存并重新打开后，三处回读均为 `addIntoBom=false`、`addIntoPcb=true`。原理图组件及其引脚连接的修改前后语义读数一致。PCB 保留原有焊盘，贴装前需对照导出的下单清单。

修改前后记录保存在同目录的 `wifi-remote-sch-before.json`、`wifi-remote-sch-after.json` 与 `wifi-remote-population-readback.json`。
