/*
 * dxl_bus.h — DYNAMIXEL Protocol 2.0 最小实现（用于 XL330 总线）
 *
 * 只做三件事：CRC16、组包（ping / sync write / sync read）、串口收发。
 * 不依赖 dynamixel_sdk，可在 MaixCAM（RISC-V Linux）与 PC 上编译。
 *
 * 校验多项式 0x8005，MSB-first，初值 0 —— 与 ROBOTIS updateCRC() 一致。
 * 已验证：ping ID=1 → FF FF FD 00 01 03 00 01 3A 14
 */
#ifndef DXL_BUS_H
#define DXL_BUS_H

#include <stdint.h>
#include <stddef.h>

#define DXL_MAX_ID        16     /* XL330 最多 15 颗，留 1 位余量 */
#define DXL_HDR_LEN       4      /* FF FF FD 00 */

#define DXL_INST_PING       0x01
#define DXL_INST_READ       0x02
#define DXL_INST_WRITE      0x03
#define DXL_INST_SYNC_READ  0x82
#define DXL_INST_SYNC_WRITE 0x83

/* 寄存器地址（XL330 / X 系列通用） */
#define DXL_ADDR_TORQUE_ENABLE 64
#define DXL_ADDR_GOAL_POSITION 132   /* 4 字节：位置 2B + 时间 2B；只写 2B 亦可 */
#define DXL_ADDR_PRESENT_POS   132   /* 只读：位置 2B + 速度 2B + 负载 2B */

/* ---- 协议层 ---- */

/* 计算 CRC16（覆盖 header + ID + LEN + INST + PARAM） */
uint16_t dxl_crc16(const uint8_t *data, size_t len);

/* 组 ping 包，返回总字节数 */
size_t dxl_build_ping(uint8_t *buf, uint8_t id);

/* 组 sync write（goal position，每颗 2 字节），
 * ids/pos 长度均为 n，pos 为原始编码值（0..4095，中间位 2048）。返回总字节数 */
size_t dxl_build_sync_write_pos(uint8_t *buf, const uint8_t *ids,
                                const int16_t *pos, int n);

/* 组 sync read（present position + velocity，每颗 4 字节） */
size_t dxl_build_sync_read(uint8_t *buf, const uint8_t *ids, int n);

/* 把一行十六进制打印到 stdout，便于对照手册 */
void dxl_dump(const char *tag, const uint8_t *buf, size_t len);

/* ---- 传输层（仅 POSIX；Windows 下只编译 selftest） ---- */
#ifndef _WIN32
int  dxl_open(const char *dev, int baud);        /* 返回 fd，失败 -1 */
void dxl_close(int fd);
int  dxl_write_all(int fd, const uint8_t *buf, size_t len);
/* 读满 len 字节或超时（毫秒）；返回实际字节数 */
int  dxl_read_timeout(int fd, uint8_t *buf, size_t len, int timeout_ms);
/* 清空接收缓冲（丢弃自己的回显） */
void dxl_flush_input(int fd);
#endif

#endif /* DXL_BUS_H */
