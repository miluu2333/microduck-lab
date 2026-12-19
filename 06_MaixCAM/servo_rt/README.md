# 实时舵机总线守护进程（XL330 @ 1 Mbaud）

一个进程，替代原厂 `robotd` 里的电机总线那一层：固定 50 Hz 同步读写 14 颗 XL330，
把每 tick 的耗时、抖动、错误数打出来。

## 为什么需要它

Python 在 1 Mbaud 下有两个绕不过去的问题：**方向切换**（一个字节 10 µs，解释器切不过来）
和**抖动**（5–20 ms，吃掉步态）。这两件事只能在一个实时进程里解决。

## 编译与自检

```bash
# PC / 板子上都需要 gcc
make                 # 生成 servo_rt
./servo_rt --selftest    # 不需要硬件，验证 CRC 与组包
```

自检会打印三个包并核对 CRC。基准值来自官方 SDK：

```
Protocol2PacketHandler().updateCRC(0, FF FF FD 00 01 03 00 01, 8) == 0x4E19
```

## 运行

```bash
# 板上（先给权限：实时优先级需要 root 或 CAP_SYS_NICE）
sudo ./servo_rt --dev /dev/ttyS1 --baud 1000000 --hz 50 --n 14 --first-id 1
```

每秒打印一行：

```
[stat] tick=50  avg=2840 us  max=3120 us  jitter_max=180 us  late=0  err=0  fb_pos[0]=2043
```

判读：`avg` 是每 tick 实际占用（含收发），`jitter_max` 是相对理想周期的迟到量，
`late` 是迟到超过 1 ms 的次数，`err` 是本秒内回包不足半数的次数。

## 关节目标怎么进来

AF_UNIX 数据报，路径 `/tmp/servo_rt.sock`，载荷 = `n × int16`（小端，原始编码 0..4095，中位 2048）。
Python 侧一行即可：

```python
import socket, struct
s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
s.sendto(struct.pack("<14h", *targets), "/tmp/servo_rt.sock")
```

主循环每 tick 非阻塞收一次：收到就覆盖，收不到沿用上一帧——**上层卡住不会拖垮 50 Hz**。

## 已知的取舍

- 回包只等 2 ms：宁可丢反馈，也不拖累周期。要全量反馈就把 `dxl_read_timeout` 的预算调到 3 ms，
  但那样 tick 会顶到 20 ms 上限。
- Ctrl-C 会把所有舵机写回 2048（中位），再退出。
- 没有做舵机掉线检测：`err` 计数只表示"回包不足半数"，具体哪颗丢了要看 `fb_pos`。
