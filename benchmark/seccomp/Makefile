# The harness is built with the host compiler and glibc + pthread only.
# This Makefile satisfies the top-level benchmark/Makefile recursion.

CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
TARGET := epoll_indefinite_wait_bench

all: $(TARGET)

$(TARGET): epoll_indefinite_wait_bench.c
	$(CC) $(CFLAGS) -pthread $< -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean