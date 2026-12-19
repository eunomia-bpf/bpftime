#ifndef _CUDA_MODULE_IMAGE_HPP
#define _CUDA_MODULE_IMAGE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace bpftime
{
namespace attach
{
enum class CudaModuleImageKind {
	Unknown,
	PtxText,
	Fatbin,
	FatbinWrapper,
	ElfCubin
};

namespace detail
{
inline bool is_ptx_whitespace(unsigned char c)
{
	return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_ptx_control(unsigned char c)
{
	return c == '\0' ||
	       (c < 0x20 && c != '\t' && c != '\r' && c != '\n') ||
	       c == 0x7f;
}

inline CudaModuleImageKind
classify_cuda_module_image_bounded(const void *image, size_t max_bytes)
{
	if (image == nullptr || max_bytes == 0)
		return CudaModuleImageKind::Unknown;
	const auto *bytes = static_cast<const unsigned char *>(image);
	if (bytes[0] == '\0')
		return CudaModuleImageKind::Unknown;
	if (max_bytes >= 4) {
		if (std::memcmp(bytes, "\x7f" "ELF", 4) == 0)
			return CudaModuleImageKind::ElfCubin;
		const uint32_t magic = static_cast<uint32_t>(bytes[0]) |
				       (static_cast<uint32_t>(bytes[1]) << 8) |
				       (static_cast<uint32_t>(bytes[2]) << 16) |
				       (static_cast<uint32_t>(bytes[3]) << 24);
		if (magic == 0xBA55ED50u)
			return CudaModuleImageKind::Fatbin;
		if (magic == 0x466243b1u)
			return CudaModuleImageKind::FatbinWrapper;
	}

	const size_t limit = std::min(max_bytes, size_t(4096));
	size_t pos = 0;
	while (pos < limit) {
		const unsigned char c = bytes[pos];
		if (is_ptx_whitespace(c)) {
			++pos;
			continue;
		}
		if (c == '/') {
			if (pos + 1 >= limit)
				return CudaModuleImageKind::Unknown;
			const unsigned char next = bytes[pos + 1];
			if (next == '/') {
				pos += 2;
				while (pos < limit) {
					const unsigned char in_comment =
						bytes[pos++];
					if (in_comment == '\n' ||
					    in_comment == '\r')
						break;
					if (is_ptx_control(in_comment))
						return CudaModuleImageKind::Unknown;
				}
				continue;
			}
			if (next == '*') {
				pos += 2;
				bool closed = false;
				while (pos < limit) {
					const unsigned char in_comment =
						bytes[pos++];
					if (is_ptx_control(in_comment))
						return CudaModuleImageKind::Unknown;
					if (in_comment == '*' && pos < limit &&
					    bytes[pos] == '/') {
						++pos;
						closed = true;
						break;
					}
				}
				if (!closed)
					return CudaModuleImageKind::Unknown;
				continue;
			}
			return CudaModuleImageKind::Unknown;
		}
		if (is_ptx_control(c))
			return CudaModuleImageKind::Unknown;
		break;
	}

	constexpr char version[] = ".version";
	constexpr size_t version_len = sizeof(version) - 1;
	if (pos + version_len >= limit)
		return CudaModuleImageKind::Unknown;
	if (std::memcmp(bytes + pos, version, version_len) != 0 ||
	    !is_ptx_whitespace(bytes[pos + version_len]))
		return CudaModuleImageKind::Unknown;
	return CudaModuleImageKind::PtxText;
}
} // namespace detail

inline CudaModuleImageKind classify_cuda_module_image(const void *image)
{
	return detail::classify_cuda_module_image_bounded(image, size_t(4096));
}

inline bool extract_bounded_ptx_text(const void *image, size_t max_bytes,
				     std::string &out)
{
	out.clear();
	if (image == nullptr || max_bytes < 4)
		return false;
	if (detail::classify_cuda_module_image_bounded(image, max_bytes) !=
	    CudaModuleImageKind::PtxText)
		return false;
	const auto *text = static_cast<const char *>(image);
	const void *nul = std::memchr(text, '\0', max_bytes);
	if (nul == nullptr)
		return false;
	out.assign(text, static_cast<const char *>(nul) - text);
	return true;
}

namespace detail
{
#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
inline thread_local int driver_load_guard_depth = 0;
} // namespace detail

struct ScopedDriverLoadGuard {
	ScopedDriverLoadGuard() noexcept
	{
		++detail::driver_load_guard_depth;
	}
	~ScopedDriverLoadGuard()
	{
		--detail::driver_load_guard_depth;
	}
	ScopedDriverLoadGuard(const ScopedDriverLoadGuard &) = delete;
	ScopedDriverLoadGuard &
	operator=(const ScopedDriverLoadGuard &) = delete;
	static bool active() noexcept
	{
		return detail::driver_load_guard_depth > 0;
	}
};

} // namespace attach
} // namespace bpftime

#endif
