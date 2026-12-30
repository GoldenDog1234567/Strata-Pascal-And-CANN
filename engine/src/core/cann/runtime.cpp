#include "runtime.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "acl/acl.h"
#endif

namespace strata::core::cann {
#ifndef ASCENDC_CPU_DEBUG
namespace {
std::mutex lifecycle;
unsigned users = 0;

void check(aclError rc, const char* operation) {
    if (rc != ACL_SUCCESS)
        throw std::runtime_error(std::string("CANN: ") + operation + " failed: " + std::to_string(rc));
}
}  // namespace
#endif

Runtime::Runtime(int device) : device_(device) {
    if (device < 0) throw std::invalid_argument("CANN: negative device ID");
#ifdef ASCENDC_CPU_DEBUG
    if (device) throw std::invalid_argument("CANN CPU twin only supports device 0");
#else
    {
        std::lock_guard<std::mutex> lock(lifecycle);
        if (!users) check(aclInit(nullptr), "aclInit");
        ++users;
    }
    try {
        // Explicit contexts do not require a shared default context or a
        // device-wide reset, which would invalidate other sessions.
        check(aclrtCreateContext(&context_, device_), "create context");
        activate();
        check(aclrtCreateStream(&stream_), "create stream");
#ifndef STRATA_CANN_SIM
        check(aclrtCreateEvent(&event_), "create event");
#endif
    } catch (...) {
        release();
        throw;
    }
#endif
}

Runtime::~Runtime() { release(); }

void Runtime::release() noexcept {
#ifndef ASCENDC_CPU_DEBUG
    drain();
    if (event_) aclrtDestroyEvent(event_);
    if (stream_) aclrtDestroyStream(stream_);
    if (context_) aclrtDestroyContext(context_);
    std::lock_guard<std::mutex> lock(lifecycle);
    if (!--users) aclFinalize();
#endif
}

void Runtime::activate() const {
#ifndef ASCENDC_CPU_DEBUG
    check(aclrtSetCurrentContext(context_), "activate context");
#endif
}

void Runtime::drain() const noexcept {
#ifndef ASCENDC_CPU_DEBUG
    if (context_) aclrtSetCurrentContext(context_);
    if (stream_) aclrtSynchronizeStream(stream_);
#endif
}

void Runtime::wait() const {
#if defined(STRATA_CANN_SIM)
    // CANN 8.3.RC1's 310P1 simulator can hang destroying the last context
    // after recording events. A session queues all work on this one stream.
    check(aclrtSynchronizeStream(stream_), "wait for simulated handoff");
#elif !defined(ASCENDC_CPU_DEBUG)
    check(aclrtRecordEvent(event_, stream_), "record handoff");
    check(aclrtSynchronizeEvent(event_), "wait for handoff");
    check(aclrtResetEvent(event_, stream_), "reset handoff");
#endif
}

void Runtime::check_budget(size_t bytes) const {
#if defined(ASCENDC_CPU_DEBUG) || defined(STRATA_CANN_SIM)
    // The simulator's driver stub can return success with invalid memory
    // counters. Bound offline tests explicitly; allocation can still fail.
    if (bytes > UINT32_MAX) throw std::invalid_argument("CANN: use an NPU for a full-size pack");
#else
    size_t available = 0, total = 0;
    check(aclrtGetMemInfo(ACL_DDR_MEM, &available, &total), "query memory");
    if (available < bytes) throw std::runtime_error("CANN: need " + std::to_string(bytes) +
                                                  " device bytes; available " + std::to_string(available));
#endif
}

Allocation::Allocation(size_t bytes, bool host) : bytes_(bytes), host_(host) {
    if (!bytes) throw std::invalid_argument("CANN: empty allocation");
#ifdef ASCENDC_CPU_DEBUG
    if (bytes > UINT32_MAX) throw std::bad_alloc();
    ptr_ = host ? ::operator new(bytes) : AscendC::GmAlloc(bytes);
    if (!ptr_) throw std::bad_alloc();
#else
    if (host) check(aclrtMallocHost(&ptr_, bytes), "allocate host staging");
    else check(aclrtMalloc(&ptr_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate device arena");
#endif
}

Allocation::~Allocation() {
#ifdef ASCENDC_CPU_DEBUG
    if (host_) ::operator delete(ptr_);
    else AscendC::GmFree(ptr_);
#else
    if (host_) aclrtFreeHost(ptr_);
    else aclrtFree(ptr_);
#endif
}

void Allocation::zero(size_t bytes) {
    if (bytes > bytes_ || host_) throw std::invalid_argument("CANN: invalid device clear");
#ifdef ASCENDC_CPU_DEBUG
    std::memset(ptr_, 0, bytes);
#else
    check(aclrtMemset(ptr_, bytes_, 0, bytes), "clear state");
#endif
}

void upload(void* dst, const void* src, size_t bytes) {
#ifdef ASCENDC_CPU_DEBUG
    std::memcpy(dst, src, bytes);
#else
    check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
#endif
}

void download(void* dst, const void* src, size_t bytes) {
#ifdef ASCENDC_CPU_DEBUG
    std::memcpy(dst, src, bytes);
#else
    check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
#endif
}

void Runtime::copy_rows(void* dst, const void* src, size_t width, size_t pitch, size_t rows) const {
    if (!width || pitch < width || rows > SIZE_MAX / pitch) throw std::invalid_argument("CANN: invalid row pitch");
    for (size_t r = 0; r < rows; ++r) {
        auto* to = static_cast<uint8_t*>(dst) + r * width;
        auto* from = static_cast<const uint8_t*>(src) + r * pitch;
#ifdef ASCENDC_CPU_DEBUG
        std::memcpy(to, from, width);
#else
        check(aclrtMemcpyAsync(to, width, from, width, ACL_MEMCPY_DEVICE_TO_DEVICE, stream_), "copy row");
#endif
    }
}
}  // namespace strata::core::cann
