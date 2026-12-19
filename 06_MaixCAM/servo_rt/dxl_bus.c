/*
 * dxl_bus.c — DYNAMIXEL Protocol 2.0 组包与串口实现
 */
#include "dxl_bus.h"

#include <stdio.h>
#include <string.h>

#ifndef _WIN32
#include <errno.h>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#include <sys/select.h>
#include <sys/ioctl.h>
#endif

/* CRC16: poly 0x8005, init 0, MSB-first（ROBOTIS updateCRC） */
uint16_t dxl_crc16(const uint8_t *data, size_t len) {
  uint16_t crc = 0;
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; b++)
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x8005) : (uint16_t)(crc << 1);
  }
  return crc;
}

static size_t put_header(uint8_t *buf, uint8_t id, uint16_t body_len, uint8_t inst) {
  buf[0] = 0xFF; buf[1] = 0xFF; buf[2] = 0xFD; buf[3] = 0x00;
  buf[4] = id;
  buf[5] = (uint8_t)(body_len & 0xFF);
  buf[6] = (uint8_t)(body_len >> 8);
  buf[7] = inst;
  return 8;
}

static size_t finish_crc(uint8_t *buf, size_t len) {
  uint16_t crc = dxl_crc16(buf, len);
  buf[len++] = (uint8_t)(crc & 0xFF);
  buf[len++] = (uint8_t)(crc >> 8);
  return len;
}

size_t dxl_build_ping(uint8_t *buf, uint8_t id) {
  size_t n = put_header(buf, id, 3, DXL_INST_PING); /* LEN = inst + crc */
  return finish_crc(buf, n);
}

size_t dxl_build_sync_write_pos(uint8_t *buf, const uint8_t *ids,
                                const int16_t *pos, int cnt) {
  /* LEN = inst(1) + addr(2) + len(2) + n*(id(1)+data(2)) + crc(2) */
  uint16_t body = (uint16_t)(1 + 2 + 2 + cnt * 3 + 2);
  size_t n = put_header(buf, 0xFE, body, DXL_INST_SYNC_WRITE);
  buf[n++] = (uint8_t)(DXL_ADDR_GOAL_POSITION & 0xFF);
  buf[n++] = (uint8_t)(DXL_ADDR_GOAL_POSITION >> 8);
  buf[n++] = 2; /* 数据长度：只要位置，不写时间 */
  buf[n++] = 0;
  for (int i = 0; i < cnt; i++) {
    buf[n++] = ids[i];
    buf[n++] = (uint8_t)(pos[i] & 0xFF);
    buf[n++] = (uint8_t)((pos[i] >> 8) & 0xFF);
  }
  return finish_crc(buf, n);
}

size_t dxl_build_sync_read(uint8_t *buf, const uint8_t *ids, int cnt) {
  /* LEN = inst(1) + addr(2) + len(2) + n*id(1) + crc(2) */
  uint16_t body = (uint16_t)(1 + 2 + 2 + cnt + 2);
  size_t n = put_header(buf, 0xFE, body, DXL_INST_SYNC_READ);
  buf[n++] = (uint8_t)(DXL_ADDR_PRESENT_POS & 0xFF);
  buf[n++] = (uint8_t)(DXL_ADDR_PRESENT_POS >> 8);
  buf[n++] = 4; /* 位置 2B + 速度 2B */
  buf[n++] = 0;
  for (int i = 0; i < cnt; i++) buf[n++] = ids[i];
  return finish_crc(buf, n);
}

void dxl_dump(const char *tag, const uint8_t *buf, size_t len) {
  printf("%-14s (%2u B):", tag, (unsigned)len);
  for (size_t i = 0; i < len; i++) printf(" %02X", buf[i]);
  printf("\n");
}

#ifndef _WIN32

static int baud_to_speed(int baud) {
  switch (baud) {
    case 9600: return B9600;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 500000: return B500000;
    case 921600: return B921600;
    case 1000000: return B1000000;
    case 2000000: return B2000000;
    case 3000000: return B3000000;
    case 4000000: return B4000000;
    default: return -1;
  }
}

int dxl_open(const char *dev, int baud) {
  int speed = baud_to_speed(baud);
  if (speed < 0) { fprintf(stderr, "unsupported baud %d\n", baud); return -1; }

  int fd = open(dev, O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) { perror("open"); return -1; }

  struct termios tio;
  if (tcgetattr(fd, &tio) != 0) { perror("tcgetattr"); close(fd); return -1; }
  cfmakeraw(&tio);
  tio.c_cflag &= ~(CSTOPB | PARENB | CRTSCTS);
  tio.c_cflag |= (CLOCAL | CREAD | CS8);
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  cfsetispeed(&tio, speed);
  cfsetospeed(&tio, speed);
  if (tcsetattr(fd, TCSANOW, &tio) != 0) { perror("tcsetattr"); close(fd); return -1; }
  tcflush(fd, TCIOFLUSH);
  return fd;
}

void dxl_close(int fd) { if (fd >= 0) close(fd); }

int dxl_write_all(int fd, const uint8_t *buf, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t w = write(fd, buf + off, len - off);
    if (w < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) { fd_set ws; FD_ZERO(&ws);
        FD_SET(fd, &ws); struct timeval tv = {0, 200000}; select(fd + 1, NULL, &ws, NULL, &tv); continue; }
      perror("write"); return -1;
    }
    off += (size_t)w;
  }
  /* 等发送移位寄存器排空，避免半双工下提前释放总线 */
  tcdrain(fd);
  return 0;
}

int dxl_read_timeout(int fd, uint8_t *buf, size_t len, int timeout_ms) {
  struct timeval tv = {timeout_ms / 1000, (timeout_ms % 1000) * 1000};
  fd_set rs; FD_ZERO(&rs); FD_SET(fd, &rs);
  if (select(fd + 1, &rs, NULL, NULL, &tv) <= 0) return 0;
  ssize_t r = read(fd, buf, len);
  return r > 0 ? (int)r : 0;
}

void dxl_flush_input(int fd) { tcflush(fd, TCIFLUSH); }

#endif /* !_WIN32 */
