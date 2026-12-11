#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t kColumnTile = 64;
constexpr uint32_t kDepthTile = 32;
constexpr uint32_t kHalfPerBlock = 16;

template <AscendC::HardEvent event>
__aicore__ inline void SyncPipes(AscendC::TPipe& pipe)
{
    const auto id = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

}  // namespace

// The host advances the A and C pointers to the first row of this partition.
// N and K are positive multiples of 16, so all half-precision DMA rows are
// 32-byte aligned, including the last slab in either dimension.
extern "C" __global__ __aicore__ void vector_tail(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t rows, uint32_t n, uint32_t k)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint32_t columnTiles = (k - 1) / kColumnTile + 1;
    const uint64_t tileCount = static_cast<uint64_t>(rows) * columnTiles;
    if (GetBlockIdx() >= tileCount) {
        return;
    }

    GlobalTensor<half> aGlobal, bGlobal;
    GlobalTensor<float> cGlobal;
    aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(b));
    cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    TPipe pipe;
    TBuf<TPosition::VECIN> aBuffer, bBuffer;
    TBuf<TPosition::VECCALC> broadcastBuffer;
    TBuf<TPosition::VECOUT> cBuffer;
    pipe.InitBuffer(aBuffer, kDepthTile * sizeof(half));
    pipe.InitBuffer(bBuffer, kDepthTile * kColumnTile * sizeof(half));
    pipe.InitBuffer(broadcastBuffer, kDepthTile * kColumnTile * sizeof(half));
    pipe.InitBuffer(cBuffer, kDepthTile * kColumnTile * sizeof(float));
    auto coefficients = aBuffer.Get<half>();
    auto panel = bBuffer.Get<half>();
    auto expanded = broadcastBuffer.Get<half>();
    auto acc = cBuffer.Get<float>();
    const DataCopyPadExtParams<half> noPad{false, 0, 0, 0};

    for (uint64_t tile = GetBlockIdx(); tile < tileCount; tile += GetBlockNum()) {
        const uint64_t row = tile / columnTiles;
        const uint32_t col = static_cast<uint32_t>(tile % columnTiles) * kColumnTile;
        const uint32_t width = k - col < kColumnTile ? k - col : kColumnTile;
        const uint32_t activeDepth = n < kDepthTile ? n : kDepthTile;
        Duplicate(acc, 0.0f, width * activeDepth);
        PipeBarrier<PIPE_V>();

        for (uint32_t start = 0; start < n;) {
            const uint32_t depth = n - start < kDepthTile ? n - start : kDepthTile;
            const uint32_t elemBytes = sizeof(half);
            DataCopyExtParams coeffCopy{1, depth * elemBytes, 0, 0, 0};
            // The GM gap is in bytes. A zero UB gap packs B rows at "width".
            DataCopyExtParams panelCopy{static_cast<uint16_t>(depth), width * elemBytes,
                                        (k - width) * elemBytes, 0, 0};
            DataCopyPad(coefficients, aGlobal[row * n + start], coeffCopy, noPad);
            DataCopyPad(panel, bGlobal[static_cast<uint64_t>(start) * k + col],
                        panelCopy, noPad);
            SyncPipes<HardEvent::MTE2_V>(pipe);
            // Brcb fills one 32-byte block per coefficient. Interleave its
            // destinations to cover up to four blocks in each UB panel row.
            const uint8_t blocksPerRow = static_cast<uint8_t>(width / kHalfPerBlock);
            BrcbRepeatParams stride{blocksPerRow, static_cast<uint8_t>(8 * blocksPerRow)};
            for (uint32_t x = 0; x < width; x += kHalfPerBlock) {
                Brcb(expanded[x], coefficients, static_cast<uint8_t>(depth / 8), stride);
            }
            PipeBarrier<PIPE_V>();
            // Row j of acc holds the FP32 partial sums for depths j mod 32.
            MulAddDst(acc, panel, expanded, static_cast<int32_t>(depth * width));
            PipeBarrier<PIPE_V>();
            SyncPipes<HardEvent::V_MTE2>(pipe);
            start += depth;
        }
        // Each pair of rows combines corresponding output columns. activeDepth
        // is 16 or 32 for the supported shapes.
        for (uint32_t pairs = activeDepth / 2; pairs > 0; pairs /= 2) {
            const uint32_t span = pairs * width;
            Add(acc, acc, acc[span], static_cast<int32_t>(span));
            PipeBarrier<PIPE_V>();
        }
        SyncPipes<HardEvent::V_MTE3>(pipe);
        DataCopyExtParams outCopy{1, width * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(cGlobal[row * k + col], acc, outCopy);
        SyncPipes<HardEvent::MTE3_V>(pipe);
    }
}
