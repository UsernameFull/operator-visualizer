# CANN 官方架构与 API 参考

参考文件固定到 `cann/asc-devkit@db86c75495b5d041b217977e24030960f4f2178e`。官方文档和图片通过原仓库查看，完整路径、字节数和 SHA-256 见[来源清单](sources.json)。

| 用途 | 官方文件 |
| --- | --- |
| A3（NPU2201）C/V 架构、容量及通路 | [npu_arch_2201.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md) |
| Ascend 950（NPU3510）C/V 架构、SIMD/SIMT 及带宽 | [npu_arch_3510.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_3510.md) |
| SIMD 寄存器与向量数据通路 | [Vector_logical_arch.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.md) |
| Vector Add API | [Add.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Add.md) |
| 向量 repeat 与分块 | [high_dim_split.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/high_dim_split.md) |
| 向量 mask 语义 | [mask.md](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/SIMD_compute/mask.md) |
| A3 官方架构图 | [sep_arch_12.png](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/guide/figures/sep_arch_12.png) |
| Ascend 950 官方架构图 | [npu_3510_hw_arch.png](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/guide/figures/npu_3510_hw_arch.png) |
| A3 官方向量存储示意图 | [a2a3_npu_arch.png](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/figures/a2a3_npu_arch.png) |
| Ascend 950 官方向量存储示意图 | [npu_3510_hw_arch_vector.png](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/figures/npu_3510_hw_arch_vector.png) |

Ascend 图展示 1 AIC + 2 AIV 代表核组的数据通路。指令队列、取指和独立 L2 卡片超出绘图范围，GM / L2 显示为片外端点。容量标签表示硬件总容量，活动格跟随当前执行计划。通路的官方带宽和推算依据记录在硬件 JSON 中。[硬件单元清单](../hardware-inventory.md)

A3 与 950 的 GM/L2 演示速度均使用估算值。参考文件 `cann/oam-tools@69ac03c08b3f9f1fc78071538c2e137c4c807434` 的第 13 行列出 Ascend 910B3 的 HBM 带宽约为 800 GB/s，原文件 SHA-256 为 `ce282875658fe0d8cea4db463ebe9008613c277b06a860b0f584533512179f32`。硬件 JSON 中的 20 核、1.8 GHz 及取整到 32 B/cycle 是演示模型的估算参数。[固定版本文件](https://gitcode.com/cann/oam-tools/blob/69ac03c08b3f9f1fc78071538c2e137c4c807434/skills/cann-npu-perfanalysis/references/hardware-specs.md#L13) · [原始字节](https://raw.gitcode.com/cann/oam-tools/raw/69ac03c08b3f9f1fc78071538c2e137c4c807434/skills/cann-npu-perfanalysis/references/hardware-specs.md)
