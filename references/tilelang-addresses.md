# TileLang 真机 DMA 地址采集

适用于 Ascend 950 的 TileLang PTO A5/VPTO 构建。先导入原始 InstrTimeline，取得包含 `compilerDump.operandAddresses` 的单阶段 JSON。需要同一构建的 `kernel.mlir`、`kernel.aibin`，以及能运行原算子的 Linux NPU 环境，包括 CANN、PTOAS、毕昇工具链、g++、PyTorch 和 torch_npu。多阶段工作负载对每个有动态候选地址的设备入口分别执行。

## 核对时间线和地址能力

在采集容器内运行 `msprof op --version` 和 `msprof op --help`。在 Ascend 950、CANN 9.2 的 msopprof 26.2.0 中，真机 `--aic-metrics=InstrTimeline` 给出 PC、流水线和起止时间；`MemoryDetail` 给出独立的带宽统计。核对原始 `trace.json` 中该子核、PC 的 `args` 和原日志的 `data loss`。指令密集时，可另采 `--instr-timeline-pipe=mte1` 或 `'--instr-timeline-pipe=mte1|cube'` 缩小范围。过滤改变可见指令，仍需地址读回来定位动态槽。独立 CAModel 波形的 bank mask、请求大小和使能表示端口活动，不能唯一确定一次真机搬运的起始地址。

## 从已有采集发现操作数

以下命令中 `SKILL` 指向安装目录，`PROFILE` 是原包，`BUILD` 是保留原生 MLIR 和 ELF 的目录。前两步可在本地执行。

```bash
python "$SKILL/tools/collect_tilelang_addresses.py" "$PROFILE" --list
python "$SKILL/tools/collect_tilelang_addresses.py" "$PROFILE" --launch-template arguments.json
```

列表给出子核、原 MLIR 行号、存储区、张量、读写方向和候选字节偏移。工具读取原生 `pto.mte_*` 的源、目的指针及 `pto.mad` 的 L0A、L0B、L0C 指针，支持由 i64 字节偏移直接转换的指针和边界、正步长已知的嵌套 `scf.for`。最多 32 种组合可用分支 PC 绑定；没有候选或组合更多时，只记录地址读回。无法插桩的行记录在采集输出中。编译器唯一定位的操作数沿用其固定范围。VF 按编译器提供的各缓冲区读写范围展示，聚合 VF 的起止时间仅属于整次调用。

## 复用原调用参数

从匹配编译缓存的生成 host（如 `host_kernel.c`）取得设备 kernel 调用顺序，从原运行器取得实参、block 数、动态 UB 字节数以及所有需要比对的输出。在 `arguments.json` 中按设备实参顺序填写。Python 形参顺序可能与设备入口不同。模板中 `type` 来自原生 MLIR。

| 字段 | 填法 |
| --- | --- |
| `blocks`、`device`、`dynamicUbBytes` | 沿用原 launch。device 默认 0，未请求动态 UB 时填 0。 |
| 输入指针 | `{"file":"q.bin"}`。保存实际 backing storage 的原始字节，文件路径相对清单解析，长度自动读取。显式零输入可填 `{"bytes":4096,"zero":true}`。 |
| 输出指针 | `{"bytes":4096,"output":true}`。原地读写的实参同时设置 `file` 和 `output`。 |
| 共享存储 | `{"alias":0,"offset":128,"bytes":256,"output":true}` 使用第 0 个参数已有存储的字节视图。共享存储的首个参数需覆盖相关范围。 |
| 标量 | 填 `{"value":128}`，按入口声明的整数、索引或浮点类型打包。 |

## 在板端采集并回放

```bash
python "$SKILL/tools/collect_tilelang_addresses.py" "$PROFILE" \
  --pto-build "$BUILD" --launch arguments.json --core 0 --output address-run
node "$SKILL/scripts/start-viewer.mjs" --capture address-run/viewer.json
```

输出目录使用新路径。默认处理所有匹配站点。要缩小范围，可组合 `--buffer <张量名>`、`--direction read|write` 或 `--line <原MLIR行号>`。工具核对原始构建摘要，生成诊断 MLIR、设备 ELF 和同构建的 PC 映射，使用相同输入先运行原核，再用 msprof 采诊断核 InstrTimeline，核对所有标记输出的 SHA-256。

| 产物 | 验收 |
| --- | --- |
| `addresses.csv`、`readback.bin` | 按原 MLIR 行、逻辑 block、subblock、各层循环下标查看真实读回。偏移单位为字节，0 是有效地址。split 写入的 `UB0+UB1` 表示两个 bank 共用同一局部偏移。 |
| `coverage.json` | `resolvedIntervals` 统计分支 PC 与读回直接对应的区间。`inferredIntervals` 统计按执行顺序唯一定位的额外区间。`narrowedIntervals` 统计仍有多个候选但范围已缩小的区间。 |
| `profile.json` | 在页面上选择 DMA，可查看槽位、方向、大小和渐进搬运。通过顺序匹配定位的指令在详情中显示“槽位推算”。 |
| `viewer.json` | 顶层 `simTrace` 和 `compilerDump` 分别记录地址实采运行的指令区间和诊断 IR。可单独导入或放入多阶段包的 `stages[].profile`。 |
| `sites.json`、`pc-map.json`、`board/`、`*-outputs.json` | 分别核对探针布局、设备 PC、原始采集及输出一致性。`board.log` 和覆盖报告保留 InstrTimeline 丢数标记。 |

诊断代码会改变 PC 和执行时序。每个包使用自身时间原点，原算子性能分析使用原始 InstrTimeline 和 PMU。某个周期的占用只能用该次运行的事件解释。VF 或 Cube 计算内部的逐拍访问需另有证据。

验收时对照 `coverage.json` 的 `operandsByOpcode` 和 `skippedSites`。按助记符检查所有观测到的搬运、计算和读写端，包括双 UB、步长写入及 Cube 输出。区间内只有与同次地址读回吻合的分支 PC 才标为地址实测。回放按指令进度插值字节数。候选槽或仅知分配范围的操作数显示在模块说明中；物理格子按已定位范围着色。时间线丢数时不得按某个 PC 出现的次序补齐循环轮次。

对于单层静态循环的 GM→L1 搬运，若启动的 block 数不超过可用 Cube 核数，且各 block 在每轮读回的地址一致，工具会尝试定位共用 PC 的指令。它按编译顺序匹配同一核的 MTE2 搬运和同一条件分支里的同步指令，允许记录缺失，也允许重叠区间以不同次序执行。只有全部可行匹配都指向同一地址，该指令才会在芯片图中填充相应槽位。

## VF 内部 UB 读写

使用同一构建目录、启动 ABI 和输入。将 DMA 采集生成的 `viewer.json` 作为输入，VF 采集器根据两个 IR 中对应的向量代码段，将站点行号换算到地址实采 IR，再附上读回数据。

```bash
python "$SKILL/tools/collect_tilelang_vf_addresses.py" address-run/viewer.json \
  --pto-build "$BUILD" --launch arguments.json --output vf-run
node "$SKILL/scripts/start-viewer.mjs" --capture vf-run/viewer.json
```

探针在原生 `pto.vecscope` 内读取参与有效地址计算的 SSA 操作数。对于返回新指针的 `vsstb`，记录每次发射前的 UB 指针。编译分配日志和原 launch 确定诊断暂存区，按硬件容量校验边界。VF 将地址写入暂存区，随后通过 V/MTE3 同步并复制到独立 GM 日志。独立的 block、subblock、站点和循环索引各用自己的位置。空槽用 −1 标记，0 B 是有效起点。

本工具支持 A5 VPTO 的静态有界循环、已识别的 f32 普通及广播加载、双向量交错加载、全宽及单元素存储，以及已知步长和完整谓词的 bf16 VSSTB。检查 `sites.json`、`readback.bin`、`vf-accesses.json` 和两份输出摘要。后者一致才生成合并包。逐站读回数为 `hits`，不支持的地址形式、掩码或分布列入 `skipped`。字节宽度、段数和步长根据原指令解码。

芯片图使用 VF 读回的地址和父指令进度估算 UB 已写字节。按 block、子核和循环下标核对单次访问时，可查看 `vf-accesses.json`。实采包保留 VF 探针 ELF 和读回文件的摘要。这次独立采集只记录地址，逐条访问没有时间戳。
