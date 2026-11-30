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
