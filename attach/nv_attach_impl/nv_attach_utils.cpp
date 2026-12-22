#include "nv_attach_utils.hpp"
#include "nv_bridge.hpp"
#include <memory>
#include <openssl/sha.h>

namespace bpftime::attach
{
std::string rewrite_ptx_target(const std::string &ptx, const std::string &sm)
{
	std::unique_ptr<char, decltype(&nv_string_free)> value(
		nv_rewrite(ptx.c_str(), sm.c_str()), nv_string_free);
	return value ? std::string(value.get()) : ptx;
}

std::string sha256(const void *data, size_t length)
{
	unsigned char hash[SHA256_DIGEST_LENGTH];
	SHA256((unsigned char *)data, length, hash);

	constexpr char hex[] = "0123456789abcdef";
	std::string out;
	out.reserve(2 * sizeof(hash));
	for (auto b : hash) {
		out += hex[b >> 4];
		out += hex[b & 15];
	}
	return out;
}

std::string get_gpu_sm_arch()
{
	if (auto *arch = std::getenv("BPFTIME_SM_ARCH"); arch && *arch)
		return arch;
	int sm = nv_compute_capability();
	if (!sm)
		return "sm_61";
	auto arch = "sm_" + std::to_string(sm);
	setenv("BPFTIME_SM_ARCH", arch.c_str(), 1);
	return arch;
}
} // namespace bpftime::attach
