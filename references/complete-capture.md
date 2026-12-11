# 全量采集规范

本规范用于 TileLang Ascend PTO、Triton Ascend 和其他需要片上回放的算子。目标是让页面同时显示真实指令区间、可审计的地址范围、编译器分配和 tensor 用途。

## 采集前固定构建

同一批次必须固定以下内容

- 算子源码、上游 commit、实际 Python 文件和函数名
- shape、dtype、stride、seed、输入输出文件和 launch ABI
- 编译缓存、kernel 名称、SoC、设备频率和 block 配置
- 生成的 IR 或 MLIR、设备 ELF、加载基址和 `aicore_binary.o`

对每一项记录 SHA-256。板端、CAModel、地址探针和 VF 探针使用同一个 ELF 与 ABI。调试重编译产生的 ELF 只能用于诊断，不能把它的 PC 映射直接附加到另一份时间线。

## 必须保留的原始产物

### CAModel

使用与算子相同的启动脚本运行一次确定性的 CAModel

```bash
msprof op simulator \
  --kernel-name="$KERNEL" \
  --launch-count=1 \
  --soc-version="$SOC" \
  --core-id=0 \
  --dump=true \
  --output="$RUN/sim" \
  "$RUN/run.sh"
```

保留 `trace.json`、`instr_log.dump`、`aicore_binary.o`、`pc_start_addr.txt`、`visualize_data.bin` 和 `sim.log`。所有实际活动的 AIC、AIV、Scalar、MTE、Vector、FixPipe 和 Cube lane 都要检查。只保留一条 lane 时必须在 `skippedLanes` 中说明。

### 真机 PMU

另起一次同构建、同输入、同 ABI 的真机运行

```bash
msprof op \
  --kernel-name="$KERNEL" \
  --launch-count=1 \
  --warm-up=1 \
  --aic-metrics=PipeUtilization,ResourceConflictRatio,Memory,L2Cache \
  --output="$RUN/device" \
  "$RUN/run.sh"
```

保留 `OpBasicInfo.csv`、`PipeUtilization.csv`、`ResourceConflictRatio.csv`、`Memory.csv`、`L2Cache.csv` 和 `device.log`。如果当前 CANN 或 SoC 不支持某项指标，记录为未采集，不能用 CAModel 时间线伪造真机 PMU。

### 地址和 VF 访问

在支持 `MemoryDetail`、地址探针或 VF 读回的设备上，使用同一个 ELF、输入和 launch ABI 采集动态地址。保留原始地址日志、`addresses.csv`、`readback.bin`、`coverage.json`、探针 ELF 和输出摘要。VF 访问使用 `collect_tilelang_vf_addresses.py`，必须保留每个站点的 IR 行、操作类型、宽度、循环范围、采样地址、命中次数和跳过原因。

950 的 VF 地址采集只能补充片上读写地址，不能改变 InstrTimeline 的周期。没有地址探针时，可以用编译固定范围或顺序推算，但在 profile 中标为 `inferred`，并显示对应证据。

## 编译语义和源码映射

profile 需要保留 `compilerDump` 中的以下字段

```json
{
  "codeKind": "mlir",
  "irFileName": "kernel.mlir",
  "irTextLines": [],
  "pcToIrMap": [],
  "kernelSource": {},
  "tritonSource": {},
  "lineTableSource": {},
  "memoryPlan": [],
  "memorySource": {},
  "gmAllocations": {},
  "operandAddresses": {},
  "operandAddressesByPc": {}
}
```

每个 `pcToIrMap` 条目至少包含 `coreId`、`pc`、`irLine`、`pipe`、`opSymbol` 和 `opText`。Triton 或 TileLang 源码映射需要记录源文件、源代码行和 IR 到源行的关系。映射必须与本次 ELF、IR 和加载基址一致。

`memoryPlan` 的每个区域需要有稳定的 `bufId` 或 tensor ID、`mem`、`offsetKiB`、`sizeKiB` 和用途 `stream`。能取得时同时记录 dtype、shape、stride、生命周期和 alias 信息。`gmAllocations` 需要有张量名、基地址、大小、方向和用途。

## 指令事件的最小语义

每个 DMA 或片上计算事件至少应包含

```json
{
  "coreId": "AIV-0",
  "pipe": "MTE2",
  "pc": "0x...",
  "startCycle": 0,
  "endCycle": 1,
  "seq": 1,
  "gmAccess": {"direction": "read", "address": 0, "bytes": 4096},
  "gmOperandName": "A",
  "memoryOperands": {"reads": [], "writes": ["UB0/raw_g"]},
  "localAccessHints": [
    {"mem": "UB0", "buffer": "raw_g", "direction": "write",
     "offsetBytes": 0, "bytes": 4096}
  ]
}
```

`buffer`、`tensor ID`、方向、偏移和字节数是颜色传播和渐进填充的依据。只记录 `UB0`、寄存器地址或 `process_bytes` 时，导入器必须保留 `Unknown`，不能按 bank、地址或指令顺序擅自指定颜色。

## 生成和导入

通用 CANN 目录使用

```bash
python tools/import_capture.py "$RUN" --output "$RUN/profile.json"
```

TileLang 使用 `tools/import_tilelang_device.py`，先把 InstrTimeline、MemoryDetail、MLIR、ELF、分配日志和原始 launch 参数放入同一构建目录。典型导入命令如下

```bash
python tools/tilelang_pto_pc.py \
  --mlir "$BUILD/kernel.mlir" \
  --elf "$TIMELINE/dump/aicore_binary.o" \
  --output "$BUILD/pc-map.json"

python tools/import_tilelang_device.py \
  --trace-dir "$TIMELINE" \
  --pmu-dir "$PMU" \
  --soc "$SOC" \
  --pto-build "$BUILD" \
  --pc-map "$BUILD/pc-map.json" \
  --launch "$BUILD/arguments.json" \
  --core 0 \
  --block 0 \
  --output "$RUN/profile.json"
```

`--launch` 用原始 ABI 和同构建 TIR 恢复 GM tensor 名称、地址大小和分配关系。`import_tilelang_device.py` 需要同时提供匹配的时间线和 PMU 目录。没有真实 PMU 时，使用 `tools/import_capture.py --only trace` 生成 CAModel 包，并在 `captureSource` 中标明缺少板端指标。

动态槽位先列出可采站点，再用同一 ABI 运行地址探针

```bash
python tools/collect_tilelang_addresses.py "$RUN/profile.json" --list
python tools/collect_tilelang_addresses.py "$RUN/profile.json" \
  --pto-build "$BUILD" \
  --launch "$BUILD/arguments.json" \
  --core 0 \
  --output "$RUN/address-run"

python tools/collect_tilelang_vf_addresses.py "$RUN/address-run/viewer.json" \
  --pto-build "$BUILD" \
  --launch "$BUILD/arguments.json" \
  --output "$RUN/vf-run"
```

有 BiSheng UB 分配报告时，使用同一份已采集 ELF 生成 `ub-plan.json`

```bash
python tools/capture_ub_plan.py \
  --report "$BUILD/memory_info_aiv.json" \
  --compiled-elf "$BUILD/kernel.o" \
  --profiled-elf "$TIMELINE/dump/aicore_binary.o" \
  --output "$TIMELINE/ub-plan.json"
```

Triton 使用同构建调试缓存和源码映射工具生成 `kernelSource` 或 `tritonSource`。profile 的顶层字段应包含 `kernelName`、`socVersion`、`freqGHz`、`collectionMode`、`captureSource`、`simTrace`、`compilerDump`，有真实 PMU 时再加入 `onChipPmu`。

## 导出前验收

在打开页面前执行以下检查

1. trace、地址探针、PC 映射、IR、源码和 ELF 的 SHA-256 与构建记录一致。
2. 每个 DMA 都能匹配一个有界 GM 分配和一个有界片上分配。偏移和字节数不能越界，重叠只能来自明确记录的 alias。
3. 每个活动 PC 都能定位到核、流水线、IR 行和源代码行。没有映射的事件必须计数并在页面中显示。
4. `localAccessHints` 的 `mem`、`buffer`、方向、偏移和字节数能覆盖所有可解码的片上访问。VF 站点的 `hits`、`skipped` 和地址回读摘要齐全。
5. 同一 DMA 在写前、写中、完成和回拖时的填充字节数连续，颜色始终来自 tensor 用途。已写但用途未知才显示灰色，不能把灰色当作空闲。
6. CAModel 起止周期、lane、频率原点和 `dataLoss` 可复核。PMU 数值只来自真机 CSV，缺失项保留为未采集。
7. 输入输出摘要与已知正确运行一致，重复运行的 kernel、ELF、指令数量和地址证据一致。

## situ_glu 类问题的诊断

如果页面显示 UB 有已写字节但所有颜色都是灰色，依次检查 `profile.json` 是否缺少 `compilerDump.irTextLines`、`pcToIrMap`、`memoryPlan` 中的 tensor 名称、事件的 `gmOperandName`、`gmTensor` 或 `localAccessHints.buffer`。这表示采集包缺少用途语义，优先补充编译导出和 launch ABI。重新采集 CAModel 地址本身不能恢复 tensor 名称。
