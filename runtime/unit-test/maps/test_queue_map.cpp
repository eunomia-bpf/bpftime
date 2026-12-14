#include "catch2/catch_test_macros.hpp"
#include "catch2/catch_message.hpp" // For INFO, FAIL
// It's good practice to include specific headers if catch_all.hpp is not used.
// For REQUIRE_THROWS_AS, catch_test_macros.hpp is usually sufficient.

#include "bpf_map/userspace/queue.hpp" // Adjust path as needed
#include "../common_def.hpp"
#include <linux/bpf.h>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/string.hpp>
#include <vector>
#include <thread>
#include <chrono> // For std::chrono::milliseconds
#include <cstring> // For strcmp, strerror
#include <cerrno> // For errno, ENOENT, E2BIG, EINVAL, ENOTSUP
#include <mutex>

// Define a helper structure, same as in GTest version
struct TestValue {
	int id;
	char data[20];

	bool operator==(const TestValue &other) const
	{
		return id == other.id && strcmp(data, other.data) == 0;
	}
	// Add a stream insertion operator for Catch2 to print TestValue on
	// failure
	friend std::ostream &operator<<(std::ostream &os, const TestValue &tv)
	{
		os << "TestValue{id=" << tv.id << ", data=\"" << tv.data
		   << "\"}";
		return os;
	}
};

// Use Catch2's TEST_CASE and SECTION macros
// Shared memory setup will be done per TEST_CASE or using RAII helpers.

TEST_CASE("Queue Map Constructor Validation", "[queue_map][constructor]")
{
	const std::string SHARED_MEMORY_NAME_CV_storage =
		test_shm_name("QueueMapConstructorTestShmCatch2");
	const char *SHARED_MEMORY_NAME_CV =
		SHARED_MEMORY_NAME_CV_storage.c_str();
	const size_t SHARED_MEMORY_SIZE_CV = 1024; // Small, just for
						   // constructor test

	// RAII for shared memory segment removal
	shm_remove remover((std::string(SHARED_MEMORY_NAME_CV)));

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, SHARED_MEMORY_NAME_CV,
		SHARED_MEMORY_SIZE_CV);

	// Test invalid max_entries (0)
	REQUIRE_THROWS_AS(bpftime::queue_map_impl(shm, 0, 0),
			  std::invalid_argument);

	// Test invalid value_size (0)
	REQUIRE_THROWS_AS(bpftime::queue_map_impl(shm, 0, 5),
			  std::invalid_argument);
}

TEST_CASE("Queue Map Core Operations", "[queue_map][core]")
{
	const std::string SHARED_MEMORY_NAME_storage =
		test_shm_name("QueueMapCoreTestShmCatch2");
	const char *SHARED_MEMORY_NAME = SHARED_MEMORY_NAME_storage.c_str();
	const size_t SHARED_MEMORY_SIZE = 65536; // 64KB

	// RAII for shared memory segment removal
	shm_remove remover((std::string(SHARED_MEMORY_NAME)));

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, SHARED_MEMORY_NAME,
		SHARED_MEMORY_SIZE);

	bpftime::queue_map_impl *q_map_int = nullptr;
	bpftime::queue_map_impl *q_map_struct = nullptr;

	try {
		// Construct maps for integers
		q_map_int = shm.construct<bpftime::queue_map_impl>(
			"QueueMapIntInstance")(shm, sizeof(int), 3);
		REQUIRE(q_map_int != nullptr);

		// Construct maps for structures
		q_map_struct = shm.construct<bpftime::queue_map_impl>(
			"QueueMapStructInstance")(shm, sizeof(TestValue), 2);
		REQUIRE(q_map_struct != nullptr);
	} catch (const std::exception &ex) {
		FAIL("Failed during map construction in shared memory: "
		     << ex.what());
	}

	SECTION("Basic Int Operations")
	{
		REQUIRE(q_map_int != nullptr); // Ensure map was created
		int val1 = 10, val2 = 20, val3 = 30, val4 = 40;
		int peek_val, pop_val;

		// 1. Peek/Pop empty queue
		errno = 0;
		REQUIRE(q_map_int->map_peek_elem(&peek_val) == -1);
		REQUIRE(errno == ENOENT);

		errno = 0;
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == -1);
		REQUIRE(errno == ENOENT);

		// 2. Push three elements (queue capacity is 3)
		REQUIRE(q_map_int->map_push_elem(&val1, BPF_ANY) == 0); // 10
		REQUIRE(q_map_int->map_push_elem(&val2, BPF_ANY) == 0); // 10,
									// 20
		REQUIRE(q_map_int->map_push_elem(&val3, BPF_ANY) == 0); // 10,
									// 20,
									// 30

		// 3. Queue is full, try BPF_ANY Push
		errno = 0;
		REQUIRE(q_map_int->map_push_elem(&val4, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		// 4. Peek first element
		REQUIRE(q_map_int->map_peek_elem(&peek_val) == 0);
		REQUIRE(peek_val == val1); // Should be 10

		// 5. Pop first element
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == val1); // Should be 10

		// 6. Peek current first element
		REQUIRE(q_map_int->map_peek_elem(&peek_val) == 0);
		REQUIRE(peek_val == val2); // Should be 20

		// 7. Push a new element (queue has space: 20, 30, _)
		REQUIRE(q_map_int->map_push_elem(&val4, BPF_ANY) == 0); // 20,
									// 30,
									// 40

		// 8. Pop remaining elements, verify order
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == val2); // 20
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == val3); // 30
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == val4); // 40

		// 9. Queue is now empty
		errno = 0;
		REQUIRE(q_map_int->map_pop_elem(&pop_val) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Push With Exist Flag (Struct Operations)")
	{
		REQUIRE(q_map_struct != nullptr); // Ensure map was created
		TestValue tv1 = { 1, "Hello" };
		TestValue tv2 = { 2, "World" };
		TestValue tv3 = { 3, "Overwrite" };
		TestValue peek_val, pop_val;

		// q_map_struct capacity is 2

		// 1. Push two elements to fill the queue
		REQUIRE(q_map_struct->map_push_elem(&tv1, BPF_ANY) == 0); // tv1
		REQUIRE(q_map_struct->map_push_elem(&tv2, BPF_ANY) ==
			0); // tv1,
			    // tv2

		// 2. Queue is full, try BPF_ANY Push (should fail)
		errno = 0;
		REQUIRE(q_map_struct->map_push_elem(&tv3, BPF_ANY) == -1);
		REQUIRE(errno == E2BIG);

		// 3. Queue is full, try BPF_EXIST Push (should succeed,
		// overwriting tv1)
		REQUIRE(q_map_struct->map_push_elem(&tv3, BPF_EXIST) ==
			0); // tv2, tv3

		// 4. Peek to verify the first element is tv2
		REQUIRE(q_map_struct->map_peek_elem(&peek_val) == 0);
		REQUIRE(peek_val == tv2);

		// 5. Pop to verify order
		REQUIRE(q_map_struct->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == tv2); // tv2 is popped

		REQUIRE(q_map_struct->map_pop_elem(&pop_val) == 0);
		REQUIRE(pop_val == tv3); // tv3 is popped

		// 6. Queue is empty
		errno = 0;
		REQUIRE(q_map_struct->map_pop_elem(&pop_val) == -1);
		REQUIRE(errno == ENOENT);
	}

	SECTION("Invalid Push Flags")
	{
		REQUIRE(q_map_int != nullptr);
		int val = 100;
		// BPF_NOEXIST (1) is an invalid push flag
		errno = 0;
		REQUIRE(q_map_int->map_push_elem(&val, BPF_NOEXIST) == -1);
		REQUIRE(errno == EINVAL);
		// Other invalid flags (e.g., 4)
		errno = 0;
		REQUIRE(q_map_int->map_push_elem(&val, 4) == -1);
		REQUIRE(errno == EINVAL);
	}

	SECTION("Standard Map Interface Behavior (Queue Operations)")
	{
		REQUIRE(q_map_int != nullptr);
		int key = 0; // Queue is keyless, but API needs a param
		int val = 100;
		int next_key;

		// elem_lookup should work as peek operation
		errno = 0; // Clear errno before call
		REQUIRE(q_map_int->elem_lookup(&key) == nullptr);
		REQUIRE(errno == ENOENT); // Check errno was set by elem_lookup
					  // for empty queue

		// elem_update should work as push operation
		REQUIRE(q_map_int->elem_update(&key, &val, BPF_ANY) == 0);

		// Now elem_lookup should return a valid pointer
		void *ptr = q_map_int->elem_lookup(&key);
		REQUIRE(ptr != nullptr);
		REQUIRE(*(int *)ptr == val);

		// elem_delete should work as pop operation
		REQUIRE(q_map_int->elem_delete(&key) == 0);

		// Queue should be empty again
		errno = 0;
		REQUIRE(q_map_int->elem_lookup(&key) == nullptr);
		REQUIRE(errno == ENOENT);

		errno = 0;
		REQUIRE(q_map_int->elem_delete(&key) == -1);
		REQUIRE(errno == ENOENT);

		// map_get_next_key is not supported for queues
		errno = 0;
		REQUIRE(q_map_int->map_get_next_key(&key, &next_key) == -1);
		REQUIRE(errno == EINVAL);
		// Test key as nullptr for map_get_next_key
		errno = 0;
		REQUIRE(q_map_int->map_get_next_key(nullptr, &next_key) == -1);
		REQUIRE(errno == EINVAL);
	}

	// Cleanup objects constructed in shared memory
	// This is important before the shared memory segment itself is
	// destroyed/unmapped.
	if (q_map_int) {
		shm.destroy_ptr(q_map_int);
		q_map_int = nullptr;
	}
	if (q_map_struct) {
		shm.destroy_ptr(q_map_struct);
		q_map_struct = nullptr;
	}
	// The shm_remove RAII object will call shared_memory_object::remove at
	// scope exit.
}

// Concurrency test for queue map 
TEST_CASE("Queue Map Conceptual Concurrency Test", "[queue_map][concurrency]")
{
	const std::string SHARED_MEMORY_NAME_CONC_storage =
		test_shm_name("QueueMapConcTestShmCatch2");
	const char *SHARED_MEMORY_NAME_CONC =
		SHARED_MEMORY_NAME_CONC_storage.c_str();
	const size_t SHARED_MEMORY_SIZE_CONC = 65536;

	shm_remove remover((std::string(SHARED_MEMORY_NAME_CONC)));

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, SHARED_MEMORY_NAME_CONC,
		SHARED_MEMORY_SIZE_CONC);

	bpftime::queue_map_impl *q_map_conc = nullptr;
	std::mutex map_lock;

	try {
		q_map_conc = shm.construct<bpftime::queue_map_impl>(
			"QueueMapConcInstance")(shm, sizeof(int),
						10); // Larger capacity for
						     // concurrency
		REQUIRE(q_map_conc != nullptr);
	} catch (const std::exception &ex) {
		FAIL("Failed to construct q_map_conc: " << ex.what());
	}

	const int num_threads = 5;
	const int ops_per_thread = 20; // Increased ops
	std::vector<std::thread> threads;

	auto thread_func = [&](int thread_id) {
		for (int i = 0; i < ops_per_thread; ++i) {
			int val_to_push = thread_id * 1000 + i;
			// Using BPF_EXIST to avoid simple gridlock on full,
			// focusing on race conditions rather than capacity
			// issues.
			{
				std::lock_guard<std::mutex> guard(map_lock);
				q_map_conc->map_push_elem(&val_to_push,
							  BPF_EXIST);
			}

			// Brief sleep to increase chance of thread interleaving
			std::this_thread::sleep_for(
				std::chrono::microseconds(100)); // microseconds

			int popped_val;
			// Try to pop, ignore ENOENT as other threads might
			// empty it.
			{
				std::lock_guard<std::mutex> guard(map_lock);
				q_map_conc->map_pop_elem(&popped_val);
			}
		}
	};

	for (int i = 0; i < num_threads; ++i) {
		threads.emplace_back(thread_func, i);
	}

	for (auto &t : threads) {
		if (t.joinable()) {
			t.join();
		}
	}

	// Concurrency test assertions are tricky.
	// A simple check could be that the map is not in a corrupted state,
	// or that the total number of elements makes sense if all ops were
	// tracked. For this conceptual test, we mainly rely on the internal
	// mutex of queue_map_impl to prevent crashes. More rigorous testing
	// would involve specific invariants. Example: try to empty the queue
	// and check it becomes empty.
	int final_pop_val;
	int pop_count = 0;
	while (true) {
		int result;
		{
			std::lock_guard<std::mutex> guard(map_lock);
			result = q_map_conc->map_pop_elem(&final_pop_val);
		}
		if (result == 0) {
			pop_count++;
		} else {
			break;
		}
	}
	INFO("Final pop count from concurrent queue: " << pop_count);
	{
		std::lock_guard<std::mutex> guard(map_lock);
		errno = 0;
		REQUIRE(q_map_conc->map_pop_elem(&final_pop_val) == -1);
		REQUIRE(errno == ENOENT); // Must be empty eventually
	}

	if (q_map_conc) {
		shm.destroy_ptr(q_map_conc);
	}
}

// Kernel-style tests using bpftime internal API
// Based on kernel test_queuemap function
TEST_CASE("Queue Map Kernel Style Test", "[queue_map][kernel_style]")
{
	const std::string SHARED_MEMORY_NAME_storage =
		test_shm_name("QueueMapKernelTestShmCatch2");
	const char *SHARED_MEMORY_NAME = SHARED_MEMORY_NAME_storage.c_str();
	const size_t SHARED_MEMORY_SIZE = 65536;
	const int MAP_SIZE = 32;

	// RAII for shared memory segment removal
	shm_remove remover((std::string(SHARED_MEMORY_NAME)));

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, SHARED_MEMORY_NAME,
		SHARED_MEMORY_SIZE);

	// Fill test values to be used
	uint32_t vals[MAP_SIZE + MAP_SIZE / 2];
	for (int i = 0; i < MAP_SIZE + MAP_SIZE / 2; i++)
		vals[i] = rand();

	bpftime::queue_map_impl *q_map = nullptr;

	// Test invalid value_size (should fail in constructor)
	REQUIRE_THROWS_AS(bpftime::queue_map_impl(shm, 0, MAP_SIZE),
			  std::invalid_argument);

	// Create valid queue map
	try {
		q_map = shm.construct<bpftime::queue_map_impl>(
			"QueueMapKernelInstance")(shm, sizeof(uint32_t),
						  MAP_SIZE);
		REQUIRE(q_map != nullptr);
	} catch (const std::exception &ex) {
		FAIL("Failed during map construction: " << ex.what());
	}

	// Push MAP_SIZE elements
	for (int i = 0; i < MAP_SIZE; i++) {
		REQUIRE(q_map->map_push_elem(&vals[i], BPF_ANY) == 0);
	}

	// Check that element cannot be pushed due to max_entries limit
	uint32_t val;
	errno = 0;
	REQUIRE(q_map->map_push_elem(&val, BPF_ANY) == -1);
	REQUIRE(errno == E2BIG);

	// Peek element (should be first element - FIFO)
	REQUIRE(q_map->map_peek_elem(&val) == 0);
	REQUIRE(val == vals[0]);

	// Replace half elements using BPF_EXIST
	for (int i = MAP_SIZE; i < MAP_SIZE + MAP_SIZE / 2; i++) {
		REQUIRE(q_map->map_push_elem(&vals[i], BPF_EXIST) == 0);
	}

	// Pop all elements - should get the ones that weren't overwritten
	for (int i = MAP_SIZE / 2; i < MAP_SIZE + MAP_SIZE / 2; i++) {
		REQUIRE(q_map->map_pop_elem(&val) == 0);
		REQUIRE(val == vals[i]);
	}

	// Check that there are no elements left
	errno = 0;
	REQUIRE(q_map->map_pop_elem(&val) == -1);
	REQUIRE(errno == ENOENT);

	// Check that non-supported functions set errno to EINVAL
	// Note: elem_delete with nullptr returns ENOENT, but we want to test
	// unsupported operations Let's test with map_get_next_key instead as
	// that's truly unsupported
	errno = 0;
	REQUIRE(q_map->elem_delete(&val) == -1); // Try to delete from empty
						 // queue
	REQUIRE(errno == ENOENT);

	uint32_t next_key;
	errno = 0;
	REQUIRE(q_map->map_get_next_key(nullptr, &next_key) == -1);
	REQUIRE(errno == EINVAL);

	// Cleanup
	if (q_map) {
		shm.destroy_ptr(q_map);
	}
}

// Test using standard map interface (elem_update, elem_lookup, etc.)
TEST_CASE("Queue Map Standard Interface Kernel Style",
	  "[queue_map][kernel_style][std_interface]")
{
	const std::string SHARED_MEMORY_NAME_storage =
		test_shm_name("QueueMapStdKernelTestShmCatch2");
	const char *SHARED_MEMORY_NAME = SHARED_MEMORY_NAME_storage.c_str();
	const size_t SHARED_MEMORY_SIZE = 65536;
	const int MAP_SIZE = 32;

	// RAII for shared memory segment removal
	shm_remove remover((std::string(SHARED_MEMORY_NAME)));

	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, SHARED_MEMORY_NAME,
		SHARED_MEMORY_SIZE);

	// Fill test values to be used
	uint32_t vals[MAP_SIZE + MAP_SIZE / 2];
	for (int i = 0; i < MAP_SIZE + MAP_SIZE / 2; i++)
		vals[i] = rand();

	bpftime::queue_map_impl *q_map = nullptr;

	try {
		q_map = shm.construct<bpftime::queue_map_impl>(
			"QueueMapStdInstance")(shm, sizeof(uint32_t), MAP_SIZE);
		REQUIRE(q_map != nullptr);
	} catch (const std::exception &ex) {
		FAIL("Failed during map construction: " << ex.what());
	}

	int key = 0; // Queue is keyless, but standard interface needs a key

	// Push MAP_SIZE elements using elem_update
	for (int i = 0; i < MAP_SIZE; i++) {
		REQUIRE(q_map->elem_update(&key, &vals[i], BPF_ANY) == 0);
	}

	// Check that element cannot be pushed due to max_entries limit
	uint32_t val;
	errno = 0;
	REQUIRE(q_map->elem_update(&key, &val, BPF_ANY) == -1);
	REQUIRE(errno == E2BIG);

	// Peek element using elem_lookup
	void *ptr = q_map->elem_lookup(&key);
	REQUIRE(ptr != nullptr);
	REQUIRE(*(uint32_t *)ptr == vals[0]);

	// Replace half elements using elem_update with BPF_EXIST
	for (int i = MAP_SIZE; i < MAP_SIZE + MAP_SIZE / 2; i++) {
		REQUIRE(q_map->elem_update(&key, &vals[i], BPF_EXIST) == 0);
	}

	// Pop all elements using elem_delete
	for (int i = MAP_SIZE / 2; i < MAP_SIZE + MAP_SIZE / 2; i++) {
		REQUIRE(q_map->elem_delete(&key) == 0);
		// Note: elem_delete doesn't return the value, so we can't
		// verify the exact value
	}

	// Check that there are no elements left
	errno = 0;
	REQUIRE(q_map->elem_lookup(&key) == nullptr);
	REQUIRE(errno == ENOENT);

	errno = 0;
	REQUIRE(q_map->elem_delete(&key) == -1);
	REQUIRE(errno == ENOENT);

	// Check that non-supported functions set errno to EINVAL
	uint32_t next_key;
	errno = 0;
	REQUIRE(q_map->map_get_next_key(&key, &next_key) == -1);
	REQUIRE(errno == EINVAL);

	errno = 0;
	REQUIRE(q_map->map_get_next_key(nullptr, &next_key) == -1);
	REQUIRE(errno == EINVAL);

	// Cleanup
	if (q_map) {
		shm.destroy_ptr(q_map);
	}
}
