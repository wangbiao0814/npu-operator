# A3 上 Cube 与 Vector 分行计算矩阵乘法

本实验计算 `A[M,N] @ B[N,K] -> C[M,K]`。输入为行主序连续 FP16，累加和输出为 FP32。两侧沿 N 完成归约，Cube 写前 `M-tail` 行，Vector 写最后 `tail` 行。实验使用两个独立的 Ascend C kernel，可以在单流串行和双流并发之间切换。本文中的 N 是归约长度，K 是输出列数。

## 在 A3 上运行

需要 Linux、A3、对应的驱动和 CANN Toolkit（包含 Ascend C 的 `ascendc.cmake`、Matmul tiling 头文件和运行库），以及 CMake 3.16+、C++17 编译器、Python 3 和 NumPy。按远端机器的安装位置加载 Toolkit 的 `set_env.sh`。从项目根目录运行：

```bash
bash run_a3.sh smoke
bash run_a3.sh sweep
```

脚本通过 pyACL 的 `acl.get_soc_name()` 获取芯片型号。也可以根据 `npu-smi info -t board -i 0 -c 0` 的 Chip Name 和 NPU Name 指定 `SOC_VERSION`，例如 `export SOC_VERSION=Ascend910_9391`，请换成实际型号。通过 `--device 1` 可选逻辑设备号。只编译可运行 `bash run_a3.sh build`。同一台机器切换 Toolkit 或目标型号时可用 `BUILD_DIR=build-另一版本` 指向独立构建目录。[昇腾硬件型号查询](https://www.hiascend.com/en-sg/document/detail/en/AscendFAQ/ProduTech/productform/hardwaredesc_0001.html)

| 实验 | 覆盖内容 |
| --- | --- |
| `smoke` | M 为 1、15、65，N 为 48，K 为 80 和 144。覆盖空主体、空尾部、非整块行、跨 Cube 列块、最后 16 个归约位置和最后 16 列。六种执行方式逐项校验。 |
| `sweep` | 读取设备 AIC 核数，在本工程 Cube 输出分块跨过一轮调度的 M 附近取 7 个点，包含边界前一行、边界和边界后 1/2/4/8/16 行。默认 N 为 256 和 1024，K 为 512；在每个形状扫描尾行数。 |

可以固定业务形状，独立改变交给 Vector 的尾行数或其核数上限。以下试验包括完整 64 行边界和紧邻边界的两个形状：

```bash
bash run_a3.sh sweep --m 512,513,516 --n 256 --k 512 \
  --tails 0,1,4,8 --vector-blocks 1,4,8 --rounds 30
```

`M` 支持正整数，`N,K` 需要是 16 的正整数倍。`--tails auto` 表示 `M % 64`，`all` 表示 M。Vector 默认可用全部 AIV，实际启动块数还受输出任务数限制。通过 `python3 bench/ablate.py --help` 可查看计时、精度和种子参数。

在 CANN 9.1 的 legacy 构建流程中，`merge_obj_text.sh` 会将链接结果写回输入 `.o`。再次构建时，若 AIC 或 AIV 的预处理对象已变成 ELF 可执行文件，工程会打印 `Recompiling linked CANN preprocess object` 并重新编译该对象。若随后仍出现 `unknown file type`，从仓库根目录执行 `python3 tools/probe_preprocess.py build`，可比较失败现场、独立编译和独立链接三个阶段的文件类型。使用自定义构建目录时，将 `build` 换为该目录。

## 如何判断是否有收益

同一形状、同一分工和同一轮次使用同一组输入。程序先将输出填成 NaN，再逐模式核对 FP64 CPU 参考和未分配行的哨兵值。默认绝对容差为 `1e-3`，相对容差为 `5e-4`。每轮随机排列模式，每条参与计算的流独立记录自己的起止事件。主机提交完两路工作后等待结果就绪，并读取同一设备时钟的微秒时间戳。所有模式的延迟都取最晚结束减去最早开始，保留两条流启动时间的差异。输入拷贝、主机读取时间戳以及输出校验在计时区间之外。[CANN 设备事件时间戳](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1780.html)

| 模式 | 实际执行 | 回答的问题 |
| --- | --- | --- |
| `cube` | 全部行走 AIC | 完整纯 Cube 基线多快？ |
| `vector` | 全部行走 AIV | 同一 Vector 实现在整题上代价多大？ |
| `body` | 仅运行 Cube 主体 | 移走尾行后实际省下多少 Cube 时间？ |
| `tail` | 仅运行 Vector 尾行 | 独立计算尾行需要多久？ |
| `serial` | 主体和尾部在同一条流依次执行 | 采用分工并做两次下发会付出多少代价？ |
| `parallel` | Cube 和 Vector 在各自的流上独立执行，各写一片输出 | 同一分工改用独立双流后，整矩阵多久完成？ |

每次运行在 `results/` 下创建一个目录。`run.json` 的 `timing_method` 为 `independent_stream_device_timestamps_us` 时使用上述计时方式。先核对该字段、`completed` 和实际核数，再打开 `comparisons.csv`。每行对应一种形状、尾行数和 AIV 核数上限，可以在同一行比较三种实现。即使只指定 `--tails 1`，纯 Cube 和纯 Vector 也都计算完整的 M 行。

| 方案 | 整矩阵耗时中位数（微秒） | 对照指标 |
| --- | --- | --- |
| 纯 Cube | `cube_median_us` | `vector_over_cube` 大于 1 表示纯 Cube 快过纯 Vector |
| 纯 Vector | `vector_median_us` | `vector_over_parallel` 大于 1 表示双流方案快过纯 Vector |
| Cube + Vector 双流 | `parallel_median_us` | `cube_over_parallel` 大于 1 表示双流方案快过纯 Cube |

三个比值均先在同一轮内相除，再对各轮取中位数。使用 `0 < tail < M` 的记录判断两路共同计算的收益。

- **稳定性**可结合 `cube_over_parallel_p10`、`cube_over_parallel_p90` 和 `parallel_win_fraction` 判断。最后一项给出双流快过纯 Cube 的轮次占比。
- **收益来源**看 `cube_minus_body_us` 和 `serial_minus_parallel_us`。前者衡量移走尾行给 Cube 省下的时间，后者衡量同一分工改用双流后省下的时间。如果双流快过串行却仍慢于完整 Cube，重叠还不足以抵消分工开销。
- **额外开销**看 `parallel_minus_max_standalone_us`。它会受到下发间隙、计时事件和共享资源竞争等因素影响。要确认设备上是否同时执行，针对一个选中的形状用 CANN 的 msprof 采集时间线，检查 `cube_body` 和 `vector_tail` 的时间区间。

`timings.csv` 给出各模式 P10、中位数、P90 和最大绝对误差。`samples.csv` 保留各轮的微秒数和执行顺序。端点 `tail=0` 和 `tail=M` 退化为一条计算路径，可用于估计测量波动。

例如，使用默认构建目录时，可用下列命令采集一个形状的时间线。正式时延比较使用上面未开启 profiler 的 sweep 数据。[msprof 采集方法](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/devaids/profiling/atlasprofiling_16_0011.html)

```bash
msprof --output=results/profile python3 bench/ablate.py \
  --out results/profile-case --m 513 --n 256 --k 512 --tails 1 --rounds 3
```

## 分块和适用范围

Cube 使用 Ascend C 高阶 Matmul，每个逻辑输出块最多覆盖 64 行 × 128 列，各 AIC 循环领取相隔 `blockDim` 的块。完整 Cube 和混合模式中的 Cube 共用相同的内部 tiling。整轮边界是这个实现的属性，结果应与对应的 `cube` 基线一起解释。要推广到业务中调用的厂商 GEMM，还需要在相同输入布局、累加精度和输出类型下另行比较。[Ascend C Matmul 使用说明](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0038.html)

Vector 每项任务覆盖 1 行 × 最多 64 列。沿 N 每次读入最多 32 个 A 系数和一个 B 面板，在 UB 内用 `Brcb` 广播系数，用 `MulAddDst` 乘加到 FP32，最后按列合并部分和。每个 AIV 使用 16,448 字节显式 UB 缓冲。每个尾行都要读取对应的 B 面板，因此随着尾行数增长，独立的 `tail` 时延和与 Cube 共享带宽的代价都值得观察。[Brcb](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/API/ascendcopapi/atlasascendc_api_07_0089.html) · [MulAddDst](https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/composite_compute/MulAddDst.html)

本地已用 CPU 指令语义替身检查 Vector 索引、精度和输出边界，并验证 Python 驱动的正常和错误路径。CANN 编译、设备精度、实际重叠与加速比需由远端 A3 运行确认。
