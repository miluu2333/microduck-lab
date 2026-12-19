/*
 * servo_rt.c — XL330 总线实时守护进程（50 Hz）
 *
 * 目标：在 MaixCAM（或任何 Linux）上以固定 50 Hz 同步读写 14 颗 XL330，
 *      把每 tick 的耗时与抖动统计出来，供 1 Mbaud 验收使用。
 *
 * 设计要点：
 *   1. 定周期用 clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME) —— 用绝对时间，
 *      不会像 sleep 那样累积漂移。
 *   2. 线程用 SCHED_FIFO 最高优先级（需要 root 或 CAP_SYS_NICE）。
 *   3. 关节目标通过 AF_UNIX 数据报接收，不阻塞主循环：每 tick 非阻塞收一次，
 *      收到就覆盖，收不到就沿用上一帧。
 *   4. 不主动"等"舵机回包超过 2 ms：宁可丢反馈，也不拖累周期。
 *
 * 编译：见 Makefile。PC 上可先 `./servo_rt --selftest` 验证组包与 CRC。
 */
#include "dxl_bus.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- selftest（跨平台） ---------------- */
static int run_selftest(void) {
  int fail = 0;

  /* 1. 已知包：ping ID=1 */
  uint8_t buf[64];
  size_t n = dxl_build_ping(buf, 1);
  const uint8_t want[] = {0xFF, 0xFF, 0xFD, 0x00, 0x01, 0x03, 0x00, 0x01, 0x19, 0x4E};
  dxl_dump("ping id=1", buf, n);
  if (n != sizeof(want) || memcmp(buf, want, n) != 0) {
    printf("  ✗ 与官方参考不一致（期望 FF FF FD 00 01 03 00 01 19 4E）\n");
    fail++;
  } else {
    printf("  ✓ CRC 与 ROBOTIS 参考包一致\n");
  }

  /* 2. 14 颗的 sync write：中心位 2048 */
  uint8_t ids[14];
  int16_t pos[14];
  for (int i = 0; i < 14; i++) { ids[i] = (uint8_t)(i + 1); pos[i] = 2048; }
  n = dxl_build_sync_write_pos(buf, ids, pos, 14);
  dxl_dump("sync_write x14", buf, n);
  printf("  → 每 tick 下行 %u B，1 Mbaud 约 %.2f ms\n",
         (unsigned)n, (double)n * 10.0 / 1e6 * 1000.0);

  /* 3. sync read：14 颗的 present position + velocity */
  n = dxl_build_sync_read(buf, ids, 14);
  dxl_dump("sync_read x14", buf, n);
  /* 回包：每颗 14 B（hdr4 + id1 + len2 + err1 + data4 + crc2） */
  printf("  → 上行 %u B + 回包 %d B，合计约 %.2f ms @1 Mbaud\n",
         (unsigned)n, 14 * 14, (double)(n + 14 * 14) * 10.0 / 1e6 * 1000.0);

  printf(fail ? "\n结果：%d 项失败\n" : "\n结果：全部通过\n", fail);
  return fail ? 1 : 0;
}

#ifndef _WIN32
/* ---------------- Linux 守护进程 ---------------- */
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>

#define SOCK_PATH "/tmp/servo_rt.sock"
#define MAX_SERVOS 16

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void add_ns(struct timespec *t, long ns) {
  t->tv_nsec += ns;
  while (t->tv_nsec >= 1000000000L) { t->tv_nsec -= 1000000000L; t->tv_sec++; }
}

/* 解析 sync read 的连续状态包：hdr4 id len2 err1 data.. crc2 */
static int parse_status(const uint8_t *b, int n, int16_t *pos, int16_t *vel, int max) {
  int found = 0, i = 0;
  while (i + 10 <= n) {
    if (b[i] == 0xFF && b[i + 1] == 0xFF && b[i + 2] == 0xFD && b[i + 3] == 0x00) {
      uint8_t id = b[i + 4];
      uint16_t len = (uint16_t)(b[i + 5] | (b[i + 6] << 8));
      int total = 4 + len;                     /* header + LEN 之后的所有字节 */
      if (i + total > n || len < 5) { i++; continue; }
      int data_len = len - 4;                  /* 去掉 inst(err1) + crc2 ... 见下 */
      /* LEN = err(1) + data + crc(2) → data = len - 3 */
      data_len = len - 3;
      if (data_len >= 4 && id >= 1 && id <= max) {
        const uint8_t *d = b + i + 7;
        pos[id - 1] = (int16_t)(d[0] | (d[1] << 8));
        vel[id - 1] = (int16_t)(d[2] | (d[3] << 8));
        found++;
      }
      i += total;
    } else {
      i++;
    }
  }
  return found;
}

int main(int argc, char **argv) {
  const char *dev = "/dev/ttyS1";
  int baud = 1000000, hz = 50, nservo = 14, selftest = 0;
  int first_id = 1;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--selftest")) selftest = 1;
    else if (!strcmp(argv[i], "--dev") && i + 1 < argc) dev = argv[++i];
    else if (!strcmp(argv[i], "--baud") && i + 1 < argc) baud = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--hz") && i + 1 < argc) hz = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--n") && i + 1 < argc) nservo = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--first-id") && i + 1 < argc) first_id = atoi(argv[++i]);
    else { fprintf(stderr, "用法: %s [--dev /dev/ttyS1] [--baud 1000000] [--hz 50] [--n 14] [--first-id 1] [--selftest]\n", argv[0]); return 2; }
  }
  if (selftest) return run_selftest();
  if (nservo < 1 || nservo > MAX_SERVOS) { fprintf(stderr, "n 超范围\n"); return 2; }

  /* 实时优先级：失败不致命，只提示（容器/非 root 常见） */
  struct sched_param sp = {.sched_priority = 80};
  if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0)
    fprintf(stderr, "[warn] SCHED_FIFO 设置失败（%s），抖动会变大；用 root 或加 CAP_SYS_NICE\n", strerror(errno));
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
    fprintf(stderr, "[warn] mlockall 失败（%s），可能被换页\n", strerror(errno));

  int fd = dxl_open(dev, baud);
  if (fd < 0) return 1;
  printf("[servo_rt] %s @ %d baud, %d 颗, %d Hz\n", dev, baud, nservo, hz);

  /* 目标接收：AF_UNIX 数据报，协议 = nservo × int16(LE) */
  int sk = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
  struct sockaddr_un addr; memset(&addr, 0, sizeof addr);
  addr.sun_family = AF_UNIX; strncpy(addr.sun_path, SOCK_PATH, sizeof(addr.sun_path) - 1);
  unlink(SOCK_PATH);
  if (sk < 0 || bind(sk, (struct sockaddr *)&addr, sizeof addr) != 0) {
    fprintf(stderr, "[warn] 目标 socket 绑定失败（%s），本次只用默认站姿\n", strerror(errno));
    sk = -1;
  } else {
    printf("[servo_rt] 目标入口: %s（%d 字节小端 int16 × %d）\n", SOCK_PATH, nservo * 2, nservo);
  }

  signal(SIGINT, on_sigint);
  signal(SIGTERM, on_sigint);

  uint8_t ids[MAX_SERVOS];
  int16_t target[MAX_SERVOS], cmd[MAX_SERVOS], fb_pos[MAX_SERVOS], fb_vel[MAX_SERVOS];
  for (int i = 0; i < nservo; i++) {
    ids[i] = (uint8_t)(first_id + i);
    target[i] = cmd[i] = 2048;             /* 中间位 = 站立 */
    fb_pos[i] = fb_vel[i] = 0;
  }

  uint8_t tx[256], rx[512];
  long period_ns = 1000000000L / hz;
  struct timespec next; clock_gettime(CLOCK_MONOTONIC, &next);

  double stat_t0 = now_s();
  long ticks = 0, miss = 0, errs = 0;
  double tick_us_sum = 0, tick_us_max = 0, jit_max_us = 0;

  while (!g_stop) {
    add_ns(&next, period_ns);
    struct timespec before; clock_gettime(CLOCK_MONOTONIC, &before);
    if (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) != 0) break;

    double t0 = now_s();
    double late_us = (t0 - ((double)next.tv_sec + (double)next.tv_nsec / 1e9)) * 1e6;
    if (late_us > jit_max_us) jit_max_us = late_us;
    if (late_us > 1000.0) miss++;

    /* 取最新目标（非阻塞，最多取一帧） */
    if (sk >= 0) {
      uint8_t tb[MAX_SERVOS * 2];
      ssize_t r = recv(sk, tb, sizeof tb, 0);
      if (r == (ssize_t)(nservo * 2)) {
        for (int i = 0; i < nservo; i++) {
          int16_t v = (int16_t)(tb[i * 2] | (tb[i * 2 + 1] << 8));
          if (v < 0) v = 0; if (v > 4095) v = 4095;
          cmd[i] = v;
        }
      }
    }

    size_t n = dxl_build_sync_write_pos(tx, ids, cmd, nservo);
    if (dxl_write_all(fd, tx, n) != 0) { errs++; continue; }

    size_t nr = dxl_build_sync_read(tx, ids, nservo);
    dxl_flush_input(fd);                    /* 丢弃写回显（单线接法必做） */
    if (dxl_write_all(fd, tx, nr) == 0) {
      int got = 0, want = nservo * 14, tries = 0;
      while (got < want && tries++ < 4) {
        int r = dxl_read_timeout(fd, rx + got, (size_t)(want - got), 1);
        if (r <= 0) break;
        got += r;
      }
      if (got > 0) {
        int found = parse_status(rx, got, fb_pos, fb_vel, nservo);
        if (found < nservo / 2) errs++;
      } else {
        errs++;
      }
    }

    double dt_us = (now_s() - t0) * 1e6;
    tick_us_sum += dt_us;
    if (dt_us > tick_us_max) tick_us_max = dt_us;
    ticks++;

    double el = now_s() - stat_t0;
    if (el >= 1.0) {
      printf("[stat] tick=%.0f  avg=%.0f us  max=%.0f us  jitter_max=%.0f us  "
             "late=%ld  err=%ld  fb_pos[0]=%d\n",
             ticks / el, tick_us_sum / ticks, tick_us_max, jit_max_us, miss, errs, fb_pos[0]);
      stat_t0 = now_s(); ticks = 0; tick_us_sum = 0; tick_us_max = 0; jit_max_us = 0;
      miss = 0; errs = 0;
    }
  }

  printf("\n[servo_rt] 停止，恢复中位\n");
  for (int i = 0; i < nservo; i++) cmd[i] = 2048;
  size_t n = dxl_build_sync_write_pos(tx, ids, cmd, nservo);
  dxl_write_all(fd, tx, n);
  dxl_close(fd);
  if (sk >= 0) { close(sk); unlink(SOCK_PATH); }
  return 0;
}

#else /* _WIN32：只提供 selftest */
int main(int argc, char **argv) {
  (void)argc; (void)argv;
  printf("[Windows] 只编译 selftest；守护进程请在 MaixCAM / Linux 上运行\n\n");
  return run_selftest();
}
#endif
