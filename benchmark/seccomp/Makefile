# Host-compiler harness (glibc + pthread only); satisfies benchmark/ recursion.
TARGET := epoll_indefinite_wait_bench
all: $(TARGET)
$(TARGET): epoll_indefinite_wait_bench.c
	$(CC) -O2 -Wall -Wextra -pthread $< -o $@
clean:; rm -f $(TARGET)
.PHONY: all clean
