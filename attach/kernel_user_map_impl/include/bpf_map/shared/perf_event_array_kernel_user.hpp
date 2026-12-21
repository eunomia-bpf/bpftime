// SPDX-License-Identifier: MIT
#pragma once

namespace bpftime
{
extern "C" void *bpftime_ringbuf_get(void *, int, void *,
				    void *(*)(void *, int *),
				    void (*)(void *, void *), int *) noexcept;

// Adapt typed factories to the same registry used by the perf output hook.
template <typename Handle> class perf_user_ringbuf_registry {
    public:
	static constexpr int capacity = 64;

	template <typename Factory>
	Handle *get_or_create(int key, Factory &&factory,
			      void (*release)(Handle *),
			      int *err_out = nullptr) noexcept
	{
		struct Call {
			Factory &make;
			void (*release)(Handle *);
		} call{ factory, release };
		return static_cast<Handle *>(bpftime_ringbuf_get(
			slots, key, &call,
			[](void *p, int *err) -> void * {
				return static_cast<Call *>(p)->make(err);
			},
			[](void *p, void *h) {
				static_cast<Call *>(p)->release(
					static_cast<Handle *>(h));
			},
			err_out));
	}

    private:
	struct {
		int id;
		void *handle;
	} slots[capacity]{};
};
} // namespace bpftime
