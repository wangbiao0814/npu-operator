#include "runner.h"
#include "cube_tile.h"
#include "acl/acl.h"
#include "aclrtlaunch_cube_body.h"
#include "aclrtlaunch_vector_tail.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include <algorithm>
#include <climits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string last_error;

void check(aclError code, const char* operation) {
    if (code != ACL_SUCCESS) {
        const char* detail = aclGetRecentErrMsg();
        throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(code) +
                                 ")" + (detail ? std::string(": ") + detail : ""));
    }
}
#define CVF_CHECK(call) check((call), #call)

void initialize_runtime() {
    // This standalone benchmark owns its ACL runtime. It can create many shape
    // contexts within one Python process without reinitializing the runtime.
    struct Runtime {
        Runtime() { CVF_CHECK(aclInit(nullptr)); }
        ~Runtime() { aclFinalize(); }
    };
    static Runtime runtime;
}

struct DeviceContext {
    aclrtContext value{};
    explicit DeviceContext(int device) {
        initialize_runtime();
        CVF_CHECK(aclrtCreateContext(&value, device));
    }
    ~DeviceContext() { aclrtDestroyContext(value); }
};

struct Stream {
    aclrtStream value{};
    Stream() { CVF_CHECK(aclrtCreateStream(&value)); }
    ~Stream() { aclrtDestroyStream(value); }
};

struct Event {
    aclrtEvent value{};
    Event() { CVF_CHECK(aclrtCreateEventWithFlag(&value, ACL_EVENT_TIME_LINE)); }
    ~Event() { aclrtDestroyEvent(value); }
    void record(aclrtStream stream) { CVF_CHECK(aclrtRecordEvent(value, stream)); }
    uint64_t timestamp_us() const {
        uint64_t timestamp = 0;
        CVF_CHECK(aclrtEventGetTimestamp(value, &timestamp));
        return timestamp;
    }
};

struct StreamTiming {
    Event begin, end;
};

struct Buffer {
    uint8_t* data{};
    size_t bytes{};
    void allocate(size_t length) {
        void* pointer = nullptr;
        CVF_CHECK(aclrtMalloc(&pointer, length, ACL_MEM_MALLOC_HUGE_FIRST));
        data = static_cast<uint8_t*>(pointer);
        bytes = length;
    }
    void upload(const void* host, size_t length) {
        allocate(length);
        CVF_CHECK(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    ~Buffer() { if (data) aclrtFree(data); }
};

platform_ascendc::PlatformAscendC& platform() {
    auto* info = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!info || !info->GetCoreNumAic() || !info->GetCoreNumAiv()) {
        throw std::runtime_error("AIC/AIV platform information unavailable");
    }
    return *info;
}

uint32_t grid_size(uint32_t rows, uint32_t k, uint32_t tile_rows, uint32_t tile_cols,
                   uint32_t core_limit) {
    uint64_t tile_count = uint64_t((rows - 1) / tile_rows + 1) * ((k - 1) / tile_cols + 1);
    return static_cast<uint32_t>(std::min<uint64_t>(tile_count, core_limit));
}

struct Runner {
    // Declared first, destroyed last. All other members belong to this context.
    DeviceContext context;
    Stream main, auxiliary;
    Buffer a, b, c, workspace, tiling;
    uint32_t m, n, k, body, aic, aiv;

    Runner(int device, uint32_t m_, uint32_t n_, uint32_t k_, uint32_t tail,
           uint32_t vector_blocks, const void* host_a, const void* host_b)
        : context(device), m(m_), n(n_), k(k_), body(m - tail) {
        auto& info = platform();
        aic = info.GetCoreNumAic();
        aiv = vector_blocks ? vector_blocks : info.GetCoreNumAiv();
        if (aiv > info.GetCoreNumAiv()) {
            throw std::invalid_argument("vector_blocks exceeds available AIV cores");
        }

        // All paths share this exact inner tiling and original GM strides. Only
        // the number of independently owned output tiles changes in a split.
        using namespace matmul_tiling;
        MatmulApiTiling planner(info);
        planner.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        planner.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
        planner.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        planner.SetOrgShape(m, k, n);
        planner.SetShape(std::min(m, cvf::kTileRows), std::min(k, cvf::kTileColumns), n);
        planner.SetBias(false);
        planner.SetBufferSpace(-1, -1, -1);
        optiling::TCubeTiling host_tiling;
        if (planner.GetTiling(host_tiling) < 0) {
            throw std::runtime_error("MatmulApiTiling::GetTiling rejected this shape");
        }
        std::vector<uint8_t> serialized(host_tiling.GetDataSize());
        host_tiling.SaveToBuffer(serialized.data(), serialized.size());
        tiling.upload(serialized.data(), serialized.size());
        workspace.allocate(std::max<size_t>(info.GetLibApiWorkSpaceSize(), 32));
        a.upload(host_a, size_t(m) * n * 2);
        b.upload(host_b, size_t(n) * k * 2);
        c.allocate(size_t(m) * k * sizeof(float));
    }

    ~Runner() {
        aclrtSetCurrentContext(context.value);
        aclrtSynchronizeStream(main.value);
        aclrtSynchronizeStream(auxiliary.value);
    }

    void cube(uint32_t rows) {
        if (!rows) return;
        uint32_t blocks = grid_size(rows, k, cvf::kTileRows, cvf::kTileColumns, aic);
        CVF_CHECK(ACLRT_LAUNCH_KERNEL(cube_body)(blocks, main.value, a.data, b.data,
                    c.data, workspace.data, tiling.data, rows, n, k));
    }

    void vector(uint32_t first_row, uint32_t rows, aclrtStream stream) {
        if (!rows) return;
        uint32_t blocks = grid_size(rows, k, 1, 64, aiv);
        auto* input = a.data + size_t(first_row) * n * 2;
        auto* output = c.data + size_t(first_row) * k * sizeof(float);
        CVF_CHECK(ACLRT_LAUNCH_KERNEL(vector_tail)(blocks, stream, input, b.data,
                    output, rows, n, k));
    }

    float measure(int mode) {
        StreamTiming primary;
        std::optional<StreamTiming> secondary;
        if (mode == CVF_PARALLEL && body > 0 && body < m) secondary.emplace();
        primary.begin.record(main.value);
        if (secondary) secondary->begin.record(auxiliary.value);
        switch (mode) {
        case CVF_CUBE: cube(m); break;
        case CVF_VECTOR: vector(0, m, main.value); break;
        case CVF_BODY: cube(body); break;
        case CVF_TAIL: vector(body, m - body, main.value); break;
        case CVF_SERIAL:
        case CVF_PARALLEL:
            cube(body);
            vector(body, m - body, secondary ? auxiliary.value : main.value);
            break;
        }
        primary.end.record(main.value);
        if (secondary) secondary->end.record(auxiliary.value);
        // All work is submitted before the host waits to read the device clock.
        CVF_CHECK(aclrtSynchronizeStream(main.value));
        if (secondary) CVF_CHECK(aclrtSynchronizeStream(auxiliary.value));
        uint64_t first = primary.begin.timestamp_us();
        uint64_t last = primary.end.timestamp_us();
        if (secondary) {
            first = std::min(first, secondary->begin.timestamp_us());
            last = std::max(last, secondary->end.timestamp_us());
        }
        if (last < first) throw std::runtime_error("invalid device event timestamps");
        return static_cast<float>(last - first);
    }
};

Runner& active(void* handle) {
    if (!handle) throw std::invalid_argument("null runner");
    auto& runner = *static_cast<Runner*>(handle);
    CVF_CHECK(aclrtSetCurrentContext(runner.context.value));
    return runner;
}

template<class F> int status(F f) {
    last_error.clear();
    try { f(); return 0; }
    catch (const std::exception& e) { last_error = e.what(); }
    catch (...) { last_error = "unknown native exception"; }
    return -1;
}
} // namespace

extern "C" int cvf_device_info(int device, uint32_t* aic, uint32_t* aiv) {
    return status([&] {
        if (!aic || !aiv) throw std::invalid_argument("null core count");
        DeviceContext context(device);
        auto& info = platform();
        *aic = info.GetCoreNumAic();
        *aiv = info.GetCoreNumAiv();
    });
}

extern "C" void* cvf_create(int device, uint32_t m, uint32_t n, uint32_t k,
                           uint32_t tail_rows, uint32_t vector_blocks,
                           const void* host_a, const void* host_b) {
    Runner* runner = nullptr;
    status([&] {
        if (!m || !n || !k || m > INT_MAX || n > INT_MAX || k > INT_MAX ||
            n % 16 || k % 16 || tail_rows > m || !host_a || !host_b) {
            throw std::invalid_argument("expected positive int32 M,N,K; N,K multiples of 16; 0<=tail<=M and valid host pointers");
        }
        runner = new Runner(device, m, n, k, tail_rows, vector_blocks, host_a, host_b);
    });
    return runner;
}

extern "C" int cvf_run(void* handle, int mode, int repeats, float* elapsed_us) {
    return status([&] {
        if (repeats <= 0 || mode < CVF_CUBE || mode > CVF_PARALLEL || !elapsed_us)
            throw std::invalid_argument("invalid timing arguments");
        auto& runner = active(handle);
        double total_us = 0;
        for (int r = 0; r < repeats; ++r) total_us += runner.measure(mode);
        *elapsed_us = static_cast<float>(total_us / repeats);
    });
}

extern "C" int cvf_poison(void* handle) {
    return status([&] {
        auto& c = active(handle).c;
        CVF_CHECK(aclrtMemset(c.data, c.bytes, 0xff, c.bytes));
    });
}

extern "C" int cvf_copy(void* handle, void* host_c) {
    return status([&] {
        if (!host_c) throw std::invalid_argument("null host output");
        auto& c = active(handle).c;
        CVF_CHECK(aclrtMemcpy(host_c, c.bytes, c.data, c.bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    });
}

extern "C" void cvf_destroy(void* handle) { delete static_cast<Runner*>(handle); }
extern "C" const char* cvf_error(void) { return last_error.c_str(); }
extern "C" const char* cvf_timing_method(void) { return "independent_stream_device_timestamps_us"; }
