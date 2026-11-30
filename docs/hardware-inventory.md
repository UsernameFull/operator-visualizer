# 硬件单元与视图范围

硬件 JSON 定义每个芯片固定的视图和可用路径。表中“卡片”表示有固定布局，“路径”表示已登记、可供执行 JSON 引用。缓存内部、计算指令宽度与分析器实测带宽采用各自的口径。

## Ascend A3 与 Ascend 950

每图展示 1 个 AIC、2 个 AIV 和逻辑 GM / L2 端点。2201、3510 行号对应固定 CANN 文档。[CANN 官方参考](references/README.md)

| 单元 | A3（2201） | 950PR / 950DT（3510） |
| --- | --- | --- |
| AIC L1、L0A、L0B、L0C | 卡片，512 / 64 / 64 / 128 KiB（2201:57–60） | 卡片，512 / 64 / 64 / 256 KiB（3510:87–90） |
| AIV UB | 每路 192 KiB 卡片（2201:55） | 每路 256 KiB 卡片，用户可用量取决于编译保留与 SIMT 配置（3510:86,107–116） |
| BT / FP Buffer | AIC 卡片，分别 1 / 2 KiB（2201:48–49） | AIC 卡片，分别 4 / 4 KiB（3510:91–92） |
| Scalar / DCache | 有 AIC 卡片，DCache 容量留空。AIV Scalar 和 DCache 超出视图范围（2201:14,22） | 有 AIC 卡片，DCache 容量留空。AIV Scalar 和 DCache 超出视图范围（3510:48–50,70–73） |
| SSBuffer | 2201 代表核组未列出 | AIC / AIV 间通信卡片，容量及可验证字节路径留空（3510:16,256–260） |
| SIMD RF | 2201 Vector 采用 UB 级逻辑路径 | 每路 SIMD RF 卡片，矢量数据寄存器上限 8 KiB（32×256 B）。UB↔RF、RF↔Vector 各有双向路径（3510:17,52–56,94–102,159–169） |
| SIMT RF / DCache | 超出视图范围 | SIMT RF、复用 UB 的 SIMT DCache、Warp Scheduler 和 Aux Scalar 超出本轮 SIMD 视图范围（3510:19–40,73,116） |

950 的 `ascend-950-vf-reuse` 投影固定 FlashKDA `UpdateStateVF` 中一个 part 的两行。每路 AIV 各加载一次 256 B decay，两次复用该寄存器，逐行在 RF 中执行独立的 Mul 和 Add，再写回 UB。每路 UB→RF 1,280 B、RF→UB 512 B。范围起止于 UB，GM 读写为 0。寄存器槽偏移用于展示，实际分配、spill 和周期带宽未测。原 950 KDA 通过“聚合读 / 聚合写”路径表达 UB 和 Vector 间逻辑访问，详细 RF 路径按事件单独点亮。[UpdateStateVF 固定源码](https://github.com/Ascend/FlashKDA/blob/212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2/flash_kda_npu/csrc/ascendc950/state.h#L39-L57)

## NVIDIA H200（CUDA SM90）

代表 SM 拥有 228 KiB SMEM 和 64K × 32-bit 通用寄存器（256 KiB）。HBM / L2 卡片是全局地址端点，涵盖设备级 HBM3e 和全 GPU 共享的片上 L2，SM 内 L1 和缓存策略超出视图范围。保留 TMA 全局地址↔SMEM 和 LSU SMEM↔RF 路径。普通全局读写使用 LSU 全局地址↔RF 路径。[H200 规格](https://www.nvidia.com/en-us/data-center/h200/) · [Hopper Tuning Guide](https://docs.nvidia.com/cuda/archive/13.0.3/hopper-tuning-guide/index.html) · [Nsight Compute 内存层次](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory)

`h200-lsu-vector-add` 回放一个 warp 沿 `ld.global` → `add.f32` → `st.global` 处理 32 个连续 FP32 值。全局读写各 128 B，TMA 和 SMEM 路径保持空闲。字节按逻辑值计，缓存事务和实际 DRAM 流量未测。[PTX 读](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld) · [PTX 写](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st)

## NVIDIA B200（DGX B200 单颗 GPU，CUDA SM100）

| 范围 | 视图与容量 |
| --- | --- |
| 一颗 B200 GPU | 180 GB（十进制）额定 HBM3e。DGX 产品规格列 8 GPU、1,440 GB 总量。HBM / L2 为逻辑全局地址端点。L2 容量、实装 SM 数、整机互连超出视图范围。 |
| 一个 SM | SMEM 228 KiB/SM、227 KiB/CTA，SMEM 与 L1 / Texture 共享 256 KiB 物理池。通用 RF 为 64K × 32 bit（256 KiB/SM），每线程最多 255 个寄存器。 |
| 一个 CTA，PTX `sm_100a` | TMEM 的可寻址上限为 512 列 × 128 lanes × 32 bit = 256 KiB，32 列为分配粒度，分配列数须为 2 的幂。单 warp 分配与释放。本图使用 CTA 可寻址口径，多个 CTA 的容量或并发占用不从该值推算。 |
| 路径 | TMA 全局地址↔SMEM、LSU 全局地址/SMEM↔RF、CUDA Cores↔RF、`tcgen05.mma` 读 SMEM 描述符或 TMEM、写 TMEM 累加器，以及 `tcgen05.ld/st` 在 TMEM↔RF 搬运。 |

[DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [CUDA 芯片列表](https://developer.nvidia.com/cuda/gpus) · [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/13.0.3/blackwell-tuning-guide/index.html) · [PTX TMEM](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#tensor-memory) · [PTX MMA](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#tcgen05-mma)

`b200-tcgen05-mma` 取 CUTLASS 教程的一次 K tile。TMA 载入 A 的 16 KiB 与 B 的 32 KiB，完成后执行四条 `128×256×16` MMA，组成 `128×256×64` tile。TMEM 申请 512 列（256 KiB），每条 MMA 写 128 KiB 有效累加值，覆盖同一片空间。首条初始化累加器，后三条各读取上一版本。CTA 同步后释放 TMEM，回放清除有效值并保留固定槽框。[CUTLASS 教程](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L237-L369)

Epilogue 只选第 0 列的前 32 个 FP32 累加值，映射到 `32dp32b.x1` 一个 warp 的读出。C 读、TMEM→RF 读和 D 写各 128 B。C 和 D 的地址在图中是分片的逻辑槽，实际全局矩阵步幅、缓存事务、共享内存 swizzle 和寄存器分配未建模。同步事件记录 PTX 的 load 就绪约束。其余累加列的 epilogue、多 K tile、2SM、multicast、集群和芯片吞吐不在此次回放范围。[CUTLASS copy traits](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/include/cute/atom/copy_traits_sm100.hpp#L1455-L1470) · [PTX TMEM load](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-ld) · [PTX wait](https://docs.nvidia.com/cuda/archive/13.0.3/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait)

CUTLASS 教程及 copy traits 原始文件的 SHA-256 分别为 `2275fd20f849ae7ba0bd265c77ab6fc8fe16b4aedd2b2cbe834cb7ea9ffddfac` 和 `4aff4fa8fc8e764ff35aeedb2b8120dee1946b7fe1eb41073d713527963eac58`。站点发布事件 JSON 和固定出处链接，许可证页面列出教程授权。[第三方许可](../observable/src/third-party-notices.md)
