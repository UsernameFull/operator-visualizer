# 小算子的事件计划示例

运行 `node scripts/build-execution-examples.mjs` 生成 `examples/executions/*.json`。生成器在开发时把算法展开为纯 JSON；运行时播放器只使用统一事件模型，没有 Add / Exp / Reduce 专用分支。

六个示例均为 A3 的单个代表性 AIV。默认使用 3 个连续 tile，每个输入 tile 为 1024 个 FP32（4 KiB）；小 tile Add 使用 6 个 tile，每个为 512 个 FP32（2 KiB），总输入长度仍为 3072 个元素。`MTE2`、`Vector`、`MTE3` 是三个独立、各自独占的资源。时间均为 `demo`，不是硬件周期、指令延迟或 profiler 结果。

| 配置 | UB 独立槽位 | 固定预留量 | 行为 |
| --- | --- | --- | --- |
| `vector-add-double.json` | A × 2、B × 2、C × 2 | 24 KiB | 输入与输出队列分别双缓冲，允许 tile 2 预取、tile 1 计算、tile 0 写回同时进行。 |
| `vector-add-small-tiles.json` | A × 2、B × 2、C × 2，每槽 2 KiB | 12 KiB | 6×2 KiB 与默认 3×4 KiB 的总长及 GM 流量相同，展示分块大小对固定分配和依赖排布的影响。 |
| `vector-add-single.json` | A × 1、B × 1、C × 1 | 12 KiB | 仍可在安全生命周期范围内重叠两阶段，但缺少三 tile 同时工作的缓冲空间。 |
| `vector-add-inplace.json` | A/C × 1、B × 1 | 8 KiB | C 每次只覆盖已经读完的 A 分片；新 tile 预取等待前 tile 输出写回释放该槽。 |
| `exp-double.json` | X × 2、Y × 2 | 16 KiB | 单输入事件；没有人为补第二个操作数。 |
| `reduce-sum.json` | X × 2、S × 2 | 8 KiB + 64 B | 一个计算事件显式读取 4096 B，生成 4 B FP32 标量，写回为单个 4 B 尾包。每个输出槽按 UB 32 B 对齐预留，版本有效大小仍为 4 B。 |

搬运按每事件最多 1 KiB 展开。Add 的计算分片为 A、B 各 256 B，产生 C 256 B；每个 1 KiB 输出包等待对应四片计算完成。Exp 的 256 B 是教学分片选择；Reduce 是语义级归约事件，没有断言完整指令树，也没有强制输入输出字节相等。

Add / Exp 的整体 tensor shape 为一维总长度 `[3072]`；每个 version 保留自己的 tile shape（默认 `[1024]`，小 tile `[512]`）。四个 Add 方案按算法、FP32 和总元素数共享比较组：每个方案 GM 读取 24 KiB、写入 12 KiB，双缓冲小 tile 的 UB 固定分配为默认的一半。Reduce 的输出是每 tile 一个标量，改变 tile 数会改变输出 shape，因此其比较组继续包含 tile 数和 tile 大小，不能与总输入量相同但输出数不同的归约方案混为同语义。

固定 `slot` 描述预留空间，`version` 描述某个 tile 的数据生命周期；释放版本不会删除或缩小固定槽位。输入在末次计算读后释放，输出在末次 MTE3 读后释放。同一槽从 tile 0 复用为 tile 2 有显式释放依赖。原位方案中 A/C 共享相同槽而非重算两份占用。

官方依据固定于 `cann/asc-devkit@db86c75495b5d041b217977e24030960f4f2178e`：[A3 / NPU2201](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.md) 说明 UB、Vector 和异步流水；[Add](https://gitcode.com/cann/asc-devkit/blob/db86c75495b5d041b217977e24030960f4f2178e/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Add.md) 说明每 repeat 每操作数 256 B。教学算法、缓冲策略和演示时长另以 `assumption` 证据标注，不冒充采集自实际 kernel。
