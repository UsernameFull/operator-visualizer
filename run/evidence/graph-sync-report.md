# Triton 与 TileLang VecAdd 同阶段 HIVM IR 验收

Triton Ascend 和 TileLang NPUIR 均在 CANN 9.2.0 的 `chj_cann_920_priv` 容器中使用物理 6 号 Ascend910B3，逻辑设备为 `npu:0`。两套用例均为 4096 元素 FP32 VecAdd，tile 为 256 元素。NPU 同步后与确定性 CPU 参考逐项对照，两套均为 0 个不一致、最大绝对误差 0.0、运行退出码 0。

## 编译与阶段

两份对照 IR 由同一个 CANN BiShengIR 2.0.0 产生。二进制为 `/usr/local/Ascend/cann-9.2.0/tools/bishengir/bin/bishengir-compile`，提交 `efb7141581c0`，SHA-256 为 `0a5584eb7c74d35f9c84569f8abb86a9f3416c0b3d6c95bde00eb6f86da06e18`。两份原始记录均含 `IR Dump After GraphSyncSolver (hivm-graph-sync-solver)`。两次 CANN 编译均退出 0。

- **Triton Ascend 3.6.0.post2，Python 3.12.15。** 带 `TRITON_DEBUG=1`、`TRITON_KERNEL_DUMP=1` 和 `TRITON_ALWAYS_COMPILE=1` 实编及运行。轮子内置编译器提交为 `f94ebe365e88`，直接运行的设备产物为 3648 字节 `.npubin`。随后用 CANN 版编译器和实际生成的 `kernel.mlir` 重放原参数，产生 3344 字节设备对象及 10416 字节宿主库。两个编译器提取出的 pass 后函数字节相同。完整 JIT 命令见 `triton/run.log`，重放命令见 `triton/cann-replay.cmd`。
- **TileLang NPUIR 0.1.2，Python 3.11.18。** 采用上游 ARM64 Ubuntu 22.04 发布轮子。参考提交 `1fc2f32a3da3a210c6ab900eb4d0a933480b0e0f` 的源码构建需要容器未配备的 MLIR 开发库和绑定。独立 `venv311` 使用已校验的 CPython 3.11 轮子，运行入口明确指定 `target="npuir"` 和 Developer 模式。包装脚本将 `--target=Ascend910B3`、`--enable-hivm-graph-sync-solver=true` 与转储选项加到实际编译器调用，产出 2768 字节 `kernel.o` 和 10416 字节 `libkernel.so`。实际调用及设备二进制在 `tilelang/run-20261203T100424Z-4Ht28c/capture/invocation-8kMqVB/`。 [TileLang 发布页](https://github.com/tile-ai/tilelang-mlir-ascend/releases/tag/v0.1.2)

## IR 对照

以下行号指各自提取后的 `graph-sync.mlir`。

| 项目 | Triton | TileLang |
| --- | --- | --- |
| GM 与 UB | GM 动态 memref，经带掩码范围计算的 subview 读写。UB 为 256 元素 FP32 tile。 | GM 动态 memref 转为长度 4096 的视图，按 `block_idx * 256` 取静态长度 256 的 subview。UB 用 `pointer_cast` 表示，输出复用第一个输入的 UB 偏移 0。 |
| 搬运与加法 | 第 58、68 行 `hivm.hir.load` 带 pad，第 73 行为 UB 上的 `hivm.hir.vadd`，第 80 行 `hivm.hir.store` 回 GM。 | 第 19、22 行 `hivm.hir.load`，第 26 行 UB `vadd`，第 30 行 `store` 回 GM。前端 `compiler-input.mlir` 中的两次 `memref.copy` 在这一后端阶段已成为 `load`。 |
| 同步 | MTE2→V 和 V→MTE3 事件分别保护读入与存回。循环内有 V→MTE2、MTE3→V 的复用依赖、管线 barrier 和末尾 `PIPE_ALL`。 | 第 23、25 行的 MTE2→V 事件保护输入，第 27、29 行 V→MTE3 事件保护存回，第 31 行为 `PIPE_ALL`。 |

两份 IR 的比较点相同。Triton 保留 blockify 循环、掩码 lowering 和缓冲重用逻辑，TileLang 表达为每块一个固定大小的 tile。报告中的同步和搬运均来自各自原件。

## Adapter 试跑

本地 `D:/project/operator-visualizer-hivm-roofline` 的 `feat/hivm-roofline` 提交为 `f1b0e693e9d276472dbc3a0fe1cbbac1e4627c94`。命令使用 Adapter 已支持的 `--chip ascend-a3`，只用于解析诊断。两个原件都在第 1 行第 1 列报 `expected module, found func.func`，退出码 1。仅包裹 `module {…}` 的诊断副本都拒绝入口中首个 FFTS ABI 参数 `%arg0: i64`，Triton 为 2:30，TileLang 为 2:23，错误为 `expected memref, found i64`。解析停在签名。工作树保持干净。

## 复现与归档

容器隔离目录为 `/root/orca-hivm-vecadd-cann920`。复验前执行 `npu-smi info` 选空闲 910B3。成功的 TileLang 入口如下，物理卡号可以替换。

```bash
docker exec chj_cann_920_priv bash /root/orca-hivm-vecadd-cann920/tilelang/run-tilelang.sh 6
```

Triton 的完整 CANN 重放命令保存在 `triton/cann-replay.cmd`。在容器中进入 `/root/orca-hivm-vecadd-cann920/triton`，加载 `/usr/local/Ascend/cann-9.2.0/set_env.sh` 后运行 `bash cann-replay.cmd`。原始 JIT 再编译和 Adapter 命令见 `reproduce.md`。

- `triton/graph-sync.mlir` SHA-256 `945c6a51e7f1d7211736a72c8bd2dbe0d0aa5f1945d0e801fb175cf7be3e2124`。原始 dump 位于 `triton/dump/`，CANN 重放原始日志为 `triton/cann-replay.raw.log`。
- `tilelang/graph-sync.mlir` SHA-256 `982a8b5d9abd3124a8a2aca7d1ef1d172f78215db7bbce01c2683229a9f27442`。原始后端 dump 为捕获目录的 `compiler.stderr`，前端 `TILELANG_DUMP_IR=1` 输出在运行目录的 `run.log`。
- 证据包还包含完整编译命令、设备二进制、环境版本、结果 NPZ、卡占用快照、进程退出码、Adapter 诊断日志和文件哈希。TorchNPU 在两套运行都记录了 32 字节内存分配 padding 提示，逐项数值验收均通过。
