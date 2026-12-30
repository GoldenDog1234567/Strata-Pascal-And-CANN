#pragma once

#include <cstddef>

namespace strata::core::cann {

// A decoder owns its context, stream and host handoff event. Make the context
// current on entry: requests for two decoders may alternate on a host thread.
class Runtime {
public:
    explicit Runtime(int device);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    void activate() const;
    void wait() const;
    void drain() const noexcept;
    void check_budget(size_t bytes) const;
    void* stream() const { return stream_; }
    void copy_rows(void* dst, const void* src, size_t width, size_t pitch, size_t rows) const;
private:
    void release() noexcept;
    int device_;
    void *context_ = nullptr, *stream_ = nullptr, *event_ = nullptr;
};

class Allocation {
public:
    explicit Allocation(size_t bytes, bool host = false);
    ~Allocation();
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    void* data() const { return ptr_; }
    void zero(size_t bytes);
private:
    void* ptr_ = nullptr;
    size_t bytes_;
    bool host_;
};

void upload(void* dst, const void* src, size_t bytes);
void download(void* dst, const void* src, size_t bytes);

}  // namespace strata::core::cann
