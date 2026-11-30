# 硬件单元清单与补齐计划

表中的 2201、3510 和 Vector_logical_arch 行号对应固定提交的 CANN 文档。CUDA 规格来自 NVIDIA H200。[CANN 官方参考](references/README.md) · [NVIDIA H200 规格](https://www.nvidia.com/en-us/data-center/h200/)
状态：**已建模** = 在 `hardware/*.json` 的 units 与视图中存在；**待补** = 事实已确认，但当前视图没有容纳位置。

## Ascend A3（2201）

| 单元 | 容量 / 说明 | 来源 | 状态 |
| --- | --- | --- | --- |
| AIC L1 | 512 KiB（可用 512 KiB − 256 B） | 2201:57 | 已建模 |
| AIC L0A / L0B | 各 64 KiB | 2201:58–59 | 已建模 |
| AIC L0C | 128 KiB | 2201:60 | 已建模 |
| AIV UB | 192 KiB | 2201:55 | 已建模 |
| **BT（BiasTable）** | **1 KiB，64 B 对齐** | 2201:48 | **待补** |
| **FP / Fixpipe Buffer** | **2 KiB，64 B 对齐** | 2201:49 | **待补** |
| **Scalar + DCache（每核）** | Scalar 单元独立存在；DCache 容量未公开 | 2201:14,22 | **待补** |
| MTE1 / MTE2 / MTE3 / Fixpipe | L1→L0A 256 B/cycle、L1→L0B 128 B/cycle 等 | 2201:63–67 | 已建模（路径） |

AIV 的 Scalar 与 AIC 的 Scalar 相互独立；A3 没有 SIMD/SIMT RF、没有 SSBuffer、跨核通信走 GM。

## Ascend 950（3510）

在 A3 基础上：

| 单元 | 容量 / 说明 | 来源 | 状态 |
| --- | --- | --- | --- |
| AIV UB | 256 KiB | 3510:107 | 已建模 |
| L1→UB / UB→L1 | 128 / 128 B/cycle | 3510:127,129 | 已建模（路径） |
| L0C→UB / L0C→L1 | 128 / 128 B/cycle | 3510:131–132 | 已建模（路径） |
| **BT** | **4 KiB** | 3510:91 | **待补** |
| **FP Buffer** | **4 KiB** | 3510:92 | **待补** |
| **SIMD RF（每 AIV）** | **≤ 8 KiB**（32×256 B）；UB 先搬入寄存器再进 Vector | 3510:17、Vector_logical_arch:34 | **待补** |
| **SIMT RF（每 AIV）** | **128 KiB** | 3510:28 | **待补** |
| **SIMT DCache** | 最大 128 KiB，复用 UB 作 cacheline，128 B 粒度 | 3510:26 | **待补** |
| **Warp Scheduler** | 每 AIV 4 个（控制单元，不属于数据通路） | 3510:27 | 仅说明 |
| **SSBuffer** | AIC↔AIV 核间通信缓冲；容量未公开 | 3510:16,258 | **待补** |
| **Aux Scalar** | SIMD VF 内部标量单元 | 3510:73 | **待补** |
| **ND-DMA Cache** | GM↔UB Loop 模式的片上缓存；容量未公开 | 3510:184 | **待补** |

## CUDA SM90（H200 / Hopper）

| 单元 | 容量 / 说明 | 状态 |
| --- | --- | --- |
| SM 数量 | 132（SXM） | 仅说明 |
| SMEM / L1 | 228 KiB，二者统一 | 已建模 |
| Registers | 64K × 32-bit = 256 KiB，mma 累加器 | 已建模 |
| Tensor Core | 每 SM 4 个，WGMMA / mma.sync | 已建模 |
| CUDA Cores | 128 FP32 lane / SM | 已建模 |
| TMA / LSU | HBM→SMEM；SMEM⇄RF | 已建模（路径） |
| **L2** | **50 MB，全卡共享（HBM/L2 现合并为一个单元）** | **待补（拆分）** |
| **Warp Scheduler** | 每 SM 4 个（控制单元） | 仅说明 |
| HBM3e | 141 GB，4.8 TB/s | 已建模（带宽） |
| TMEM | **SM90 没有**（Blackwell tcgen05 才引入） | 不建模 |

## 补齐所需的布局改动

现有 `cv` 视图（1600×1060）没有空闲走廊：AIC 的 `L0A→Cube`、`L0B→Cube`、`Cube→L0C` 与 AIV 的 `GM→UB`、`UB→GM` 已经占满可用通道。直接插入单元会压到既有连线（试过，几何测试立刻报 “route crosses card”）。

因此补齐分两步：

1. 画布扩到 **1600×1300**：AIC 增加一行 `BT / FP / Scalar / DCache`，每个 AIV 增加一列 `SIMD RF / SIMT RF / SIMT DCache / Scalar`，950 再加 `SSBuffer`（AIC 与 AIV 之间）与 `ND-DMA`（GM 与 UB 之间）。
2. 重新路由受影响的约 30 条既有连线，并给新路径补 `bandwidth` 类别（BT/FP/RF 统一按 128 B/cycle，标 `assumption`）。

新增单元只在结构里出现，不被任何执行计划使用，因此都以虚线+空闲卡片呈现；测试需要把“分组拥有全部资源”从相等放宽为超集。
