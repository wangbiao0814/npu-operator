#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "cube_tile.h"

using namespace AscendC;
using namespace matmul;

extern "C" __global__ __aicore__ void cube_body(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                 GM_ADDR workspace, GM_ADDR tiling_gm,
                                                 uint32_t rows, uint32_t n, uint32_t k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    TCubeTiling tiling;
    auto words = reinterpret_cast<uint32_t*>(&tiling);
    auto global_words = reinterpret_cast<__gm__ uint32_t*>(tiling_gm);
    static_assert(sizeof(TCubeTiling) % sizeof(uint32_t) == 0, "TCubeTiling word alignment");
    for (unsigned i = 0; i < sizeof(TCubeTiling) / sizeof(uint32_t); ++i) {
        words[i] = global_words[i];
    }

    using Input = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using Output = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    Matmul<Input, Input, Output, Output> mm;
    SetSysWorkspace(workspace);
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling);
    GlobalTensor<half> matrix_a, matrix_b;
    GlobalTensor<float> matrix_c;
    matrix_a.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a));
    matrix_b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(b));
    matrix_c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));

    const uint32_t col_tiles = (k + cvf::kTileColumns - 1) / cvf::kTileColumns;
    const uint32_t row_tiles = (rows + cvf::kTileRows - 1) / cvf::kTileRows;
    const uint64_t tile_count = static_cast<uint64_t>(row_tiles) * col_tiles;
    for (uint64_t tile = GetBlockIdx(); tile < tile_count; tile += GetBlockNum()) {
        uint32_t row = (tile / col_tiles) * cvf::kTileRows;
        uint32_t col = (tile % col_tiles) * cvf::kTileColumns;
        uint32_t height = rows - row < cvf::kTileRows ? rows - row : cvf::kTileRows;
        uint32_t width = k - col < cvf::kTileColumns ? k - col : cvf::kTileColumns;
        // CANN calls the reduction dimension K and the output width N.
        // Tiling retains the original leading dimensions for B and C.
        mm.SetSingleShape(height, width, n);
        mm.SetTensorA(matrix_a[static_cast<uint64_t>(row) * n]);
        mm.SetTensorB(matrix_b[col]);
        mm.IterateAll(matrix_c[static_cast<uint64_t>(row) * k + col]);
        mm.End();
    }
}
