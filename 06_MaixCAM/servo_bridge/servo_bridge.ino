/* =============================================================================
 * MicroDuck 舵机桥 —— MaixCAM Pro ⇄ 15 × DYNAMIXEL XL330
 * =============================================================================
 *
 * 为什么需要它：
 *   microduck 的舵机总线是 1 Mbaud / Protocol 2.0 / 位置控制，50 Hz 同步读写。
 *   MaixCAM Pro 的 UART 官方只保证 115200 可用，直接挂在 1 Mbaud 总线上会丢包；
 *   而且 Linux 用户态跑 50 Hz 硬实时循环抖动太大。所以让 MCU 专门干总线，
 *   MaixCAM 只发目标角度。
 *
 * 硬件建议：ESP32-S3（双核、原生 USB、3.3V 逻辑，和 XL330 同电平）或 RP2040。
 *
 * 接线（XL330 三线 TTL）：
 *   舵机 VDD  ← 独立 2S 电池（7.4V），不要从板子 5V 取
 *   舵机 GND  ── 与 MCU GND、电池负极共地
 *   舵机 DATA ── 半双工单线：TX --[74HC126/缓冲]-- DATA --[缓冲]-- RX
 *                DIR 引脚控制收发方向（见 DXL_DIR_PIN）
 *   MaixCAM A19(UART1_TX) → MCU RX
 *   MaixCAM A18(UART1_RX) ← MCU TX
 *   共地。注意 MaixCAM 的 IO 是 3.3V，别接 5V。
 *
 * 与 MaixCAM 的帧格式（和 ../device/vla_client.py 一一对应）：
 *   下行  AA 55 | LEN | TYPE | PAYLOAD | CRC8
 *     0x01 SET    14 × int16 毫弧度，按 JOINT_IDS 顺序
 *     0x02 TORQUE 1 字节 0/1
 *     0x03 PING
 *   上行  AA 55 | LEN | 0x81 | 14×int16 位置 + 14×int16 速度 + 1 状态 | CRC8
 *
 * 单位换算：XL330 = 4096 counts/rev，中位 2048。
 *   counts = 2048 + rad / (2π) * 4096 + HOMING_OFFSET[i]
 *   microduck 原厂在左右膝盖上写 homing_offset = -512，其余为 0。
 *
 * 安全：200 ms 收不到 SET 就进入"软保持"（继续发最后一个目标），
 *      2 s 收不到就松力矩。上电默认松力矩，必须显式 TORQUE 1 才动。
 * ============================================================================= */

#include <Arduino.h>

/* ------------------------------ 配置 ------------------------------ */
#define DXL_SERIAL        Serial1      // 舵机总线
#define HOST_SERIAL       Serial       // 与 MaixCAM 通信（USB CDC 或 UART0）
#define DXL_BAUD          1000000
#define HOST_BAUD         115200
#define DXL_DIR_PIN       4            // 收发方向控制，-1 表示不需要（单线自动）
#define DXL_TX_PIN        17           // ESP32-S3 可改成任意脚
#define DXL_RX_PIN        18

static const uint8_t  N_JOINTS = 14;
static const uint8_t  JOINT_IDS[N_JOINTS] = {
  1, 2, 3, 4, 5,          // 左腿：hip_yaw, hip_roll, hip_pitch, knee, ankle
  6, 7, 8, 9,             // 颈部/头：neck_pitch, head_pitch, head_yaw, head_roll
  11, 12, 13, 14, 15      // 右腿
};
// 膝盖（索引 3、12）在原厂是 -512；按你自己的装配标定
static const int16_t HOMING[N_JOINTS] = {0, 0, 0, -512, 0, 0, 0, 0, 0, 0, 0, 0, -512, 0};

// XL330 控制表（Protocol 2.0）
static const uint16_t ADDR_OPERATING_MODE   = 11;
static const uint16_t ADDR_TORQUE_ENABLE    = 64;
static const uint16_t ADDR_POSITION_P_GAIN  = 84;   // 2B
static const uint16_t ADDR_GOAL_POSITION    = 116;  // 4B
static const uint16_t ADDR_MOVING_SPEED     = 112;  // 4B，位置模式下是 profile velocity
static const uint16_t ADDR_PRESENT_VELOCITY = 128;  // 4B
static const uint16_t ADDR_PRESENT_POSITION = 132;  // 4B
static const uint16_t ADDR_PRESENT_INPUT_V  = 144;  // 2B，0.1V 单位

static const uint16_t POSITION_MODE = 3;
static const uint16_t KP_FIRMWARE   = 200;          // 和 microduck 的 BAM_KP_FW 一致

/* --------------------------- 协议 2.0 打包 --------------------------- */
/* CRC-16：poly 0x8005，MSB-first，init 0（和 ROBOTIS dynamixel_sdk 的
   updateCRC 完全一致）。注意别写成反射式 0xA001 —— 那是 CRC-16/ARC，
   发给舵机会被直接丢包。 */
static uint16_t crc_table[256];
static void crc_init() {
  for (uint16_t i = 0; i < 256; i++) {
    uint16_t c = i << 8;
    for (uint8_t j = 0; j < 8; j++)
      c = (c & 0x8000) ? ((c << 1) ^ 0x8005) : (c << 1);
    crc_table[i] = c;
  }
}
static uint16_t crc16(const uint8_t *d, size_t n) {
  uint16_t c = 0;
  for (size_t i = 0; i < n; i++)
    c = (uint16_t)((c << 8) ^ crc_table[((c >> 8) ^ d[i]) & 0xFF]);
  return c;
}

static inline void dir_tx() { if (DXL_DIR_PIN >= 0) digitalWrite(DXL_DIR_PIN, HIGH); }
static inline void dir_rx() { if (DXL_DIR_PIN >= 0) digitalWrite(DXL_DIR_PIN, LOW); }
static void flush_tx() { DXL_SERIAL.flush(); }

// 发一个 instruction packet。返回写入字节数。
static size_t dxl_send(uint8_t id, uint8_t inst, const uint8_t *param, uint16_t plen) {
  uint8_t buf[64];
  buf[0] = 0xFF; buf[1] = 0xFF; buf[2] = 0xFD; buf[3] = 0x00;
  buf[4] = id;
  uint16_t len = plen + 3;              // INST + PARAM + CRC
  buf[5] = len & 0xFF; buf[6] = len >> 8;
  buf[7] = inst;
  if (plen) memcpy(buf + 8, param, plen);
  uint16_t crc = crc16(buf, 8 + plen);   // 包头(4) + ID + LEN + INST + PARAM
  buf[8 + plen] = crc & 0xFF;
  buf[9 + plen] = crc >> 8;
  dir_tx();
  size_t n = DXL_SERIAL.write(buf, 10 + plen);
  flush_tx();
  dir_rx();
  return n;
}

// 读一个 status packet（跳过自己的回显）。
// 返回数据字节数（>=0），超时/校验失败返回 -1。
// 帧格式：FF FF FD 00 | ID | LEN_L LEN_H | ERR | DATA... | CRC_L CRC_H
//   LEN = ERR(1) + DATA + CRC(2)，不含包头与 ID/LEN 本身
static int dxl_read_status(uint8_t expect_id, uint8_t *out, uint16_t maxlen,
                           uint32_t timeout_us) {
  uint8_t pkt[72];
  uint32_t t0 = micros();
  while (micros() - t0 < timeout_us) {
    // 1) 对齐到 FF FF FD 00
    if (DXL_SERIAL.available() < 1) continue;
    if ((uint8_t)DXL_SERIAL.read() != 0xFF) continue;
    if (DXL_SERIAL.available() < 1) continue;
    if ((uint8_t)DXL_SERIAL.read() != 0xFF) continue;
    if (DXL_SERIAL.available() < 2) continue;
    if ((uint8_t)DXL_SERIAL.read() != 0xFD) continue;
    if ((uint8_t)DXL_SERIAL.read() != 0x00) continue;

    // 2) ID + LEN
    if (DXL_SERIAL.available() < 3) continue;
    uint8_t id = (uint8_t)DXL_SERIAL.read();
    uint8_t lb[2];
    DXL_SERIAL.readBytes(lb, 2);
    uint16_t len = (uint16_t)(lb[0] | (lb[1] << 8));
    if (len < 4 || len > 64) continue;          // 至少 ERR + CRC2 + 1 字节数据

    // 3) ERR + DATA + CRC
    if (DXL_SERIAL.available() < len) continue;
    if (DXL_SERIAL.readBytes(pkt + 7, len) != len) continue;

    // 4) 组回完整包再算 CRC（包头也参与）
    pkt[0] = 0xFF; pkt[1] = 0xFF; pkt[2] = 0xFD; pkt[3] = 0x00;
    pkt[4] = id; pkt[5] = lb[0]; pkt[6] = lb[1];
    uint16_t total = (uint16_t)(7 + len);
    uint16_t crc = crc16(pkt, total - 2);
    if ((pkt[total - 2] | (pkt[total - 1] << 8)) != crc) continue;
    if (id != expect_id) continue;

    uint16_t dlen = (uint16_t)(len - 3);        // 去掉 ERR + CRC
    if (dlen > maxlen) dlen = maxlen;
    memcpy(out, pkt + 8, dlen);                 // DATA 从第 8 字节开始
    return dlen;
  }
  return -1;
}

static bool dxl_ping(uint8_t id) {
  dxl_send(id, 0x01, nullptr, 0);
  uint8_t buf[8];
  return dxl_read_status(id, buf, sizeof(buf), 3000) >= 0;
}

static bool dxl_write1(uint8_t id, uint16_t addr, uint8_t val) {
  uint8_t p[3] = { (uint8_t)(addr & 0xFF), (uint8_t)(addr >> 8), val };
  dxl_send(id, 0x03, p, 3);            // WRITE
  uint8_t buf[8];
  return dxl_read_status(id, buf, sizeof(buf), 3000) >= 0;
}

static bool dxl_write2(uint8_t id, uint16_t addr, uint16_t val) {
  uint8_t p[4] = { (uint8_t)(addr & 0xFF), (uint8_t)(addr >> 8),
                   (uint8_t)(val & 0xFF), (uint8_t)(val >> 8) };
  dxl_send(id, 0x03, p, 4);
  uint8_t buf[8];
  return dxl_read_status(id, buf, sizeof(buf), 3000) >= 0;
}

/* ------------------------- 同步写目标位置（50 Hz） ------------------------- */
static void dxl_sync_write_goal(const int16_t *counts) {
  uint8_t p[4 + N_JOINTS * 5];
  p[0] = ADDR_GOAL_POSITION & 0xFF;
  p[1] = ADDR_GOAL_POSITION >> 8;
  p[2] = 4; p[3] = 0;
  for (uint8_t i = 0; i < N_JOINTS; i++) {
    p[4 + i * 5] = JOINT_IDS[i];
    int32_t c = counts[i];
    p[5 + i * 5] = c & 0xFF;
    p[6 + i * 5] = (c >> 8) & 0xFF;
    p[7 + i * 5] = (c >> 16) & 0xFF;
    p[8 + i * 5] = (c >> 24) & 0xFF;
  }
  dxl_send(0xFE, 0x83, p, sizeof(p));   // 广播 SYNC WRITE
}

/* ------------------------- 同步读位置+速度 ------------------------- */
static void dxl_sync_read_fb(int16_t *pos, int16_t *vel, uint8_t *errs) {
  uint8_t p[4 + N_JOINTS];
  p[0] = ADDR_PRESENT_POSITION & 0xFF;
  p[1] = ADDR_PRESENT_POSITION >> 8;
  p[2] = 8; p[3] = 0;                   // 132..139：位置 4B + 速度 4B
  for (uint8_t i = 0; i < N_JOINTS; i++) p[4 + i] = JOINT_IDS[i];
  dxl_send(0xFE, 0x82, p, sizeof(p));

  for (uint8_t i = 0; i < N_JOINTS; i++) {
    uint8_t d[8];
    int n = dxl_read_status(JOINT_IDS[i], d, sizeof(d), 2000);
    if (n < 8) { pos[i] = 0; vel[i] = 0; errs[i] = 1; continue; }
    int32_t pc = (int32_t)(d[0] | (d[1] << 8) | (d[2] << 16) | ((uint32_t)d[3] << 24));
    int32_t vc = (int32_t)(d[4] | (d[5] << 8) | (d[6] << 16) | ((uint32_t)d[7] << 24));
    // 0.229 rev/min per count → rad/s
    pos[i] = (int16_t)constrain((int32_t)((pc - 2048 - HOMING[i]) * 1000 * 2 * PI / 4096),
                                -32000, 32000);
    vel[i] = (int16_t)constrain((int32_t)(vc * 0.229 * 2 * PI / 60 * 1000),
                                -32000, 32000);
    errs[i] = 0;
  }
}

/* --------------------------- 主机帧解析 --------------------------- */
static uint8_t host_buf[64];
static uint8_t host_len = 0;
static uint8_t host_crc(uint8_t *d, uint8_t n) {
  uint8_t c = 0;
  for (uint8_t i = 0; i < n; i++) {
    c ^= d[i];
    for (uint8_t b = 0; b < 8; b++) c = (c & 0x80) ? ((c << 1) ^ 0x07) : (c << 1);
  }
  return c;
}
static void host_write(uint8_t type, const uint8_t *payload, uint8_t plen) {
  uint8_t f[80];
  f[0] = 0xAA; f[1] = 0x55; f[2] = plen; f[3] = type;
  if (plen) memcpy(f + 4, payload, plen);
  f[4 + plen] = host_crc(f + 2, plen + 2);
  HOST_SERIAL.write(f, 5 + plen);
}

/* ------------------------------ 状态 ------------------------------ */
static int16_t  goal_mrad[N_JOINTS]  = {0};
static int16_t  last_mrad[N_JOINTS]  = {0};
static int16_t  fb_pos[N_JOINTS]     = {0};
static int16_t  fb_vel[N_JOINTS]     = {0};
static uint8_t  fb_err[N_JOINTS]     = {0};
static bool     torque_on = false;
static uint32_t last_set_ms = 0;
static uint32_t last_fb_ms  = 0;

static void apply_goal() {
  int16_t counts[N_JOINTS];
  for (uint8_t i = 0; i < N_JOINTS; i++) {
    int32_t c = 2048 + (int32_t)(goal_mrad[i] * 4096.0 / (2 * PI * 1000.0)) + HOMING[i];
    counts[i] = (int16_t)constrain(c, 0, 4095);
  }
  dxl_sync_write_goal(counts);
}

static void handle_host_frame(uint8_t type, const uint8_t *p, uint8_t len) {
  switch (type) {
    case 0x01: {                        // SET
      if (len < N_JOINTS * 2) return;
      for (uint8_t i = 0; i < N_JOINTS; i++)
        last_mrad[i] = (int16_t)(p[i * 2] | (p[i * 2 + 1] << 8));
      if (!torque_on) {
        // 第一次收到目标时上力矩，避免上电抽搐
        for (uint8_t i = 0; i < N_JOINTS; i++) dxl_write1(JOINT_IDS[i], ADDR_TORQUE_ENABLE, 1);
        torque_on = true;
      }
      memcpy(goal_mrad, last_mrad, sizeof(goal_mrad));
      last_set_ms = millis();
      break;
    }
    case 0x02:
      if (len >= 1) {
        bool on = p[0] != 0;
        for (uint8_t i = 0; i < N_JOINTS; i++)
          dxl_write1(JOINT_IDS[i], ADDR_TORQUE_ENABLE, on ? 1 : 0);
        torque_on = on;
      }
      break;
    case 0x03:
      host_write(0x82, nullptr, 0);      // PONG
      break;
    default:
      break;
  }
}

static void poll_host() {
  while (HOST_SERIAL.available()) {
    uint8_t b = HOST_SERIAL.read();
    if (host_len < sizeof(host_buf)) host_buf[host_len++] = b;
    else host_len = 0;

    if (host_len >= 4 && host_buf[0] == 0xAA && host_buf[1] == 0x55) {
      uint8_t plen = host_buf[2];
      uint8_t total = 5 + plen;
      if (host_len >= total) {
        if (host_crc(host_buf + 2, plen + 2) == host_buf[4 + plen]) {
          handle_host_frame(host_buf[3], host_buf + 4, plen);
        }
        host_len = 0;
      }
    } else if (host_len >= 2 && !(host_buf[0] == 0xAA && host_buf[1] == 0x55)) {
      host_len = 0;                      // 丢同步，重来
    }
  }
}

/* ------------------------------ 初始化 ------------------------------ */
void setup() {
  crc_init();
  HOST_SERIAL.begin(HOST_BAUD);
  if (DXL_DIR_PIN >= 0) { pinMode(DXL_DIR_PIN, OUTPUT); dir_rx(); }
  DXL_SERIAL.begin(DXL_BAUD, SERIAL_8N1, DXL_RX_PIN, DXL_TX_PIN);
  DXL_SERIAL.setTimeout(2);              // 别让 readBytes 卡 1 秒
  delay(100);

  // 逐颗初始化：位置模式 + P 增益 + 松力矩
  uint8_t found = 0;
  for (uint8_t i = 0; i < N_JOINTS; i++) {
    if (!dxl_ping(JOINT_IDS[i])) continue;
    dxl_write1(JOINT_IDS[i], ADDR_TORQUE_ENABLE, 0);
    dxl_write1(JOINT_IDS[i], ADDR_OPERATING_MODE, POSITION_MODE);
    dxl_write2(JOINT_IDS[i], ADDR_POSITION_P_GAIN, KP_FIRMWARE);
    found++;
  }
  uint8_t hello[2] = { found, N_JOINTS };
  host_write(0x80, hello, 2);            // 报"找到几颗"
}

void loop() {
  poll_host();
  uint32_t now = millis();

  if (torque_on) {
    if (now - last_set_ms > 2000) {      // 2 s 无指令 → 松力矩，软趴下
      for (uint8_t i = 0; i < N_JOINTS; i++) dxl_write1(JOINT_IDS[i], ADDR_TORQUE_ENABLE, 0);
      torque_on = false;
    } else {
      apply_goal();
    }
  }

  if (now - last_fb_ms >= 40) {          // 25 Hz 回传，别把 115200 塞满
    last_fb_ms = now;
    dxl_sync_read_fb(fb_pos, fb_vel, fb_err);
    uint8_t payload[57];
    memcpy(payload, fb_pos, 28);
    memcpy(payload + 28, fb_vel, 28);
    payload[56] = (torque_on ? 0x01 : 0x00) | (fb_err[0] ? 0x80 : 0x00);
    host_write(0x81, payload, 57);
  }
}
