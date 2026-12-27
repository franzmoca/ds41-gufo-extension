#ifndef GUFO_CORE_PLATFORM_ASYNC_READER_HPP_
#define GUFO_CORE_PLATFORM_ASYNC_READER_HPP_

#include <cstdint>
#include <memory>

#include <gufo/ext/platform/mapped_file.hpp>

namespace gufo::md41_store {

struct AsyncReadRequest {
  platform::PlatformFile file = platform::kInvalidFile;
  std::uint64_t offset = 0;
  std::uint32_t bytes = 0;
  void* buffer = nullptr;
  std::uint64_t user_data = 0;
};

struct AsyncReadCompletion {
  std::uint64_t user_data = 0;
  std::int64_t result = 0;  // bytes read, or negative errno
};

/// Single-threaded asynchronous positional file reader (io_uring on Linux).
/// Keeps submissions in strict caller order so NVMe sequential prefetchers stay
/// engaged. Returns nullptr from Create() on platforms without support.
class AsyncReader {
public:
  struct Impl;

  static std::unique_ptr<AsyncReader> Create(std::uint32_t entries) noexcept;
  ~AsyncReader() noexcept;
  AsyncReader(const AsyncReader&) = delete;
  AsyncReader& operator=(const AsyncReader&) = delete;

  /// Enqueues up to `count` reads (must not exceed free ring capacity) and
  /// submits them to the kernel in order.
  bool Submit(const AsyncReadRequest* reqs, std::uint32_t count) noexcept;

  /// Collects up to `max_out` completions, waiting until at least
  /// `min_complete` are available (0 for non-blocking poll). Returns -1 on
  /// fatal syscall error.
  int Wait(AsyncReadCompletion* out, std::uint32_t max_out,
           std::uint32_t min_complete) noexcept;

private:
  explicit AsyncReader(Impl* impl) noexcept : impl_(impl) {}
  Impl* impl_ = nullptr;
};

}  // namespace gufo::md41_store

#endif  // GUFO_CORE_PLATFORM_ASYNC_READER_HPP_
