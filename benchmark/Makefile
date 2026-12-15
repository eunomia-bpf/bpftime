all: benchmark test
test: test.c
	gcc test.c -g -O3 -lpthread -o test

# test with the files in bpf-loader. bpf_performance has no Makefile: the
# Benchmarks workflow clones and builds it separately, so skip it here.
TEST_CASES_DIRS=$(filter-out $(SKIP_TESTS) bpf_performance,$(shell ls -l $(./) | grep ^d | awk '{print $$9}'))
benchmark: $(TEST_CASES_DIRS)

.PHONY:$(TEST_CASES_DIRS)
# build the test cases
$(TEST_CASES_DIRS):
	make -C $(TEST_EXAMPLE_DIR)$@/
