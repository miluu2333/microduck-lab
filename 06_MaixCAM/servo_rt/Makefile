# 通用；板上直接 make，PC 上只用来跑 selftest
CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
LDFLAGS ?=

TARGET  := servo_rt
SRC     := dxl_bus.c servo_rt.c
HDR     := dxl_bus.h

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

# 不需要硬件：核对 CRC 与组包
test: $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o servo_rt_selftest $(SRC) $(LDFLAGS)
	./servo_rt_selftest --selftest

# 交叉编译（在 x86 上给板子编）
cross:
	aarch64-linux-gnu-gcc $(CFLAGS) -static -o $(TARGET)-aarch64 $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET) servo_rt_selftest servo_rt_selftest.exe $(TARGET)-aarch64 *.o

.PHONY: all test cross clean
