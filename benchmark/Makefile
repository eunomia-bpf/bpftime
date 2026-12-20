all: benchmark test
test: test.c
	gcc test.c -g -O3 -lpthread -o test

# CMake-only benchmarks are built by the top-level build. Recurse only into
# directories with their own Makefile.
TEST_CASES_DIRS=$(filter-out $(SKIP_TESTS),$(patsubst %/Makefile,%,$(wildcard */Makefile)))
benchmark: $(TEST_CASES_DIRS)

.PHONY:$(TEST_CASES_DIRS)
# build the test cases
$(TEST_CASES_DIRS):
	make -C $(TEST_EXAMPLE_DIR)$@/
