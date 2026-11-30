# KDA 默认完整流程：源码证据与时间边界

主页使用 `examples/executions/kda-{a3,950}-{pregram,solve,recurrence}.json`，由 `scripts/build-kda-full.mjs` 生成。两平台均覆盖 Pre-Gram → Solve / WU → 完整 K2，使用 execution DSL v3。tensor 位置、字节与依赖为**源码推导**，所有事件时长为 **demo**；独立历史 profiler 不为这些事件提供实测时间。

## 完整流程的选取范围

- `M=64, Dk=Dv=128`，两个 resident head 槽各两个连续 chunk，tile key 为 `h0c0`、`h0c1`、`h1c0`、`h1c1`。resident 槽不等于相邻实际 head，`actualHeadIds:null`。
- 选择 BF16 Q/K/V/g、非空 bias、有效 64 行与非空 FP32 初始 state。完整输出为 BF16，最终 state 为 FP32。其它 dtype、tail、尺寸、空初始 state 和可选优化分支不在本次计划内。
- Pre-Gram 的两个 AIV 分别处理同一 head 的 chunk0 / chunk1，各自覆盖完整 D128；K2 的两个 AIV 则分别处理同一 head 的 value `[0:64]` / `[64:128]`。不能把两种分工互相套用。
- 950 使用默认 Prefix VF、Row VF、Solve VF 和 K2 direct CV；PRE_CV、SOLVE_L1、RESIDUAL_VF、STATE_PACK_VF 关闭。K2 的 UpdateStateVF 仍启用。A3 使用常规 Vector 和 GM 交接路径。
- 各阶段单独编译内存计划。Pre-Gram 与 Solve、Solve 与 K2 的交接结果明确位于 GM；950 K2 的片上通路不延伸为其它阶段的隐式直连。不同 kernel 的槽位偏移、预留与 demo 时轴不合并。

## 阶段数据边界

`metadata.boundary` 中的端口使用 `{key,version}`，例如 `h0c0.L` 和 `h0c0.W`。后续阶段输入必须能追溯到先前 GM 输出；单位阵和初始 state 等外部数据显式标记 `external:true`。`executionWorkflowManifest` 校验 key、dtype、shape、字节及切片覆盖，阶段编译与测试验证每个输出字节已提交且在阶段末仍可供消费。

| 阶段 | 所选范围内的输出 | 每 tile 的 shape / dtype |
| --- | --- | --- |
| Pre-Gram | 四个 tile × `Qg,Kg,Rk,Rv,decay,L,Aqk`，共 28 项 GM 结果 | Qg/Kg/Rk/Rv `[64,128]` BF16；decay `[128]` FP32；L `[64,64]` FP32；Aqk `[64,64]` BF16 |
| Solve / WU | 四个 tile × `W,U`，共 8 项 GM 结果 | W `[64,128]` BF16；U `[64,128]` FP32 |
| K2 | 每 tile 两个 value64 输出，另有两槽 × 两个 value64 final state，共 12 项 GM 结果 | 输出半片 `[64,64]` BF16；final state 半片 `[64,128]` FP32 |

Pre→Solve 有 12 个交接端口；Pre→K2 有 16 个，Solve→K2 有 8 个。K2 的四个 FP32 initial state 半片为外部输入。主页可独立切换阶段或从头连播；连播仅按阶段完成顺序挂载下一个计划，不声明实际 stream 重叠或同一物理核驻留。

## 官方覆盖范围

默认 `master@b8a96a6db49e785ba0ee103e9d87d2588ffcc4f2` 包含 CUDA Prepare 和 Recurrence。固定的 `dev_npu@212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2` 同时包含两阶段 CUDA、A3 共享 Pre-Gram / Solve / GM Recurrence，以及 950 共享 K1 / direct C/V K2。950 的专用 Pre-CV 与 Solve L1 可选分支位于 `fwd_kernel1_pre_gram_cv.cpp` 和 `fwd_kernel1_solve_l1.cpp`。旧快照的 `adapter/` 和探针入口仅见于历史树，活跃计划由合并后的 `pre_gram.h`、`solve.h`、`common.h` 和 `state.h` 提供证据。[master 树](https://api.github.com/repos/Ascend/FlashKDA/git/trees/b8a96a6db49e785ba0ee103e9d87d2588ffcc4f2?recursive=1) [dev_npu 树](https://api.github.com/repos/Ascend/FlashKDA/git/trees/212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2?recursive=1)

## CUDA SM90

Prepare 展开一个 CHUNK16×D128 的完整 CTA tile。归一化因子以 FP32 保存，参与衰减运算后才生成 BF16 的 Q/K MMA 操作数。六个 workspace 由 TMA 写入 GM，在 Recurrence 中重新装载。Recurrence 选择带初态和末态的 FP32 TMA 分支，每次搬运 64 KiB 的 128×128 状态。SMEM 中另有 32 KiB BF16 投影供 MMA，更新使用 RF 的 FP32 carry。根据流水顺序，输出为 BF16，流水排空后再从 carry 写出 FP32 末态。标量 A_log 读取、部分尾块、其他状态 dtype 与多 chunk 交叠在本例范围外。[Prepare](https://github.com/Ascend/FlashKDA/blob/212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2/csrc/smxx/fwd_kernel1.cuh) [Recurrence](https://github.com/Ascend/FlashKDA/blob/212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2/csrc/smxx/fwd_kernel2.cuh)

## Pre-Gram 的计算与源码

主源码为 `flash_kda_npu/csrc/ascendc/fwd_kernel1_pre_gram.cpp`。950 的 prefix、row VF 与 Cube Gram 在 `ascendc950/pre_gram.h`，装载与写回帮助函数见 `common.h`，路径均在 `flash_kda_npu/csrc/` 下。事件逐一携带文件 / 行依据，源码 SHA-256 保存在 `metadata.sourceSnapshots`。

阶段包含 gate 激活、β sigmoid、行 prefix、Q/K FP32 归一化、BF16 RINT 边界，再生成 Qg/Kg/Rk/Rv。Gram 使用两个 32-row band 的 reference16 / reference48；band0 的 key 以 reference48 重发得到 Gx，覆写 Gram 的 `[32:64,0:32]` 跨 band 区域。Aqk 采用含对角下三角 mask 并 BF16 舍入，L 保留严格下三角 FP32，decay 来自最后一行 prefix。

两轮 READY8 / DONE9 按 level flag 复用：前一轮 post / DONE 完成后才能再次 READY。950 默认 PRE_CV=0，因此 Gram 的中间值和 Cube 结果仍经 GM。TPipe 的所有 UB scratch 和队列预留均计入容量，未画成活动 tensor 的预留不自动成为可用空间；偏移采用逻辑展示位置。

## Solve / WU 的计算与源码

| 事件族 | 主要证据 |
| --- | --- |
| I32 装载、对角 / L21 gather、负号与零块、逐行求逆、BF16 export | `ascendc/fwd_kernel1_solve_wide.cpp:90–183` |
| 950 SolveRowVF | `ascendc950/solve.h:74`，由 wide `:127` 调用 |
| A3 两次 coupling MMAD、P16 留 L1、最终下左块写回 | `ascendc/fwd_kernel1_solve_assemble.cpp:60–138` |
| 950 按 tile 装入 Lneg / X11、首次 MMAD、P16 经 GM、再装入 X22 与 P16、第二次 MMAD | `ascendc950/solve.h:32–53`。两次 StoreNd 的 BF16 舍入见 `ascendc950/common.h:45` |
| 完整逆矩阵一次 GM→L1，RHS 预取、W/U MMAD 和写回 | `ascendc/fwd_kernel1_solve_cube.cpp:52–116` |
| assembly / WU scoped TPipe 顺序复用 | `ascendc/fwd_kernel1_solve_fused.cpp:3–11` |

上表路径均以 `flash_kda_npu/csrc/` 为前缀。事件顺序按内核展开，不做交错：wide 是"eye / 全部对角 / 全部 L21 装载 → `MTE2_V` 等待 → 负号、零块、逐行求逆、BF16 cast → `V_MTE3` 等待 → 零块、对角、Lneg 写回"三段（`fwd_kernel1_solve_wide.cpp:90–183`）。A3 assembly 按 block 批量装入 Lneg / X11 / X22，等待 `MTE2_MTE1` 后做两轮 MMAD，P16 保留在 L1，最终批量写回 X21。950 assembly 逐 tile 装入 Lneg / X11，第一次 MMAD 后将 BF16 P16 写入 GM 的 X21 临时区，再装入 X22 并重载 P16，最后做第二次 MMAD 并写回 X21。两种 WU 均按 block 先批量装载 A16 与 RHS，再逐 chunk MMAD 和 Fixpipe。求逆对象为 `I+L`；wide 对系数预先取负，逐行使用此前已提交的 inverse rows。每个 tile 包含两个 32×32 对角逆以及两个 coupling MMAD：

```text
X11 = (I+L11)^-1                  X22 = (I+L22)^-1
Lneg21 = BF16_RINT(-L21)
P16 = BF16_RINT(Lneg21 @ X11)
X21 = BF16_RINT(X22 @ P16)
X = [[X11, 0], [X21, X22]]
W = BF16_RINT(X @ Rk)             U = FP32(X @ Rv)
```

coupling 不再增加第二个负号。A3 的 P16 留在 L1；950 默认 SOLVE_L1=0，第一次 BF16 结果写入本 tile 的 GM X21 区，再读取作为第二次 MMAD 的输入。对角、上右零和最终下左块全部就绪后，才加载完整 BF16 X。W/U 各一次完整 `64×128×64` MMAD；输出 value64 半片仅拆分写回观察范围。

wide 是 AIV_ONLY kernel，fused assembly / WU 是 AIC_ONLY kernel；stream event / caller join 表示控制边界。wide 默认 NC12 / NCH6 保留完整 UB 预算，本计划只展开四个选定实例。源码 UB 为 `[row,instance,lane]` 交错，本图按独立 instance 紧凑投影；该假设同时出现在页面 notes 和事件 assumption 中，事件次序不等同向量指令发射次序、物理地址或实测时间。

WU 的 FP32 L0C 使用真实 CO1 NZ `[N/16,M,16]` 源范围，区别于上述 UB 逻辑投影。每个 row 的 value64 半片从四个 16-column 块各读 64 B，源 offset 为 `(half*4+nb)*4096+row*64`，GM 目的按 ND 行连续写入。W 写回缩为 BF16，U 保留 NoQuant FP32；测试核对源 / 目的范围并验证完整覆盖。

## 完整 K2 的计算与源码

A3 主证据为 `flash_kda_npu/csrc/ascendc/fwd_kernel2_persistent.cpp`；950 为 `flash_kda_npu/csrc/ascendc950/fwd_kernel2_cv.cpp` 及 `common.h`、`state.h`。两个 resident 槽各完整经过 chunk0 与 chunk1：

```text
D1 = W16 · S16ᵀ                  D2 = Qg16 · S16ᵀ
R16 = BF16_RINT(U32-D1)
D3 = Aqk16 · R16                  D4 = R16ᵀ · Kg16
O16 = BF16(scale·D2+D3)
S32 ← S32 ⊙ decay + D4
```

FP32 state 在 UB 常驻，chunk1 必须消费 chunk0 的更新值；最终完整 FP32 state 写回 GM。A3 的 S16、D1–D4 和 residual 使用 GM 交接。950 的 S16 / residual 发布到 L1，D1 / D3 / D4 经 FIXPIPE 到选定 AIV 的 UB；D2 保留 L0C 到其消费阶段。每个 head 的 ready / consume / update-free 关系和固定 `%4` RX 槽借用约束后续覆盖，不能仅依赖动画时长保护槽位。

A3 动态 TPipe 分配使用逻辑偏移；950 片上显式 offset 保留为源码 physical 分区，GM 仍为逻辑展示位。两个计划保留 MAXH=4 等固定预留预算，只使选中的两个 resident state 有效。D4 的 NZ L0C 切片按真实列块读取；UB / GM 的行主序接收 tile 是明确的消费视图，不由矩阵 shape 反推物理 bank 或寄存器分配。

## 搬运字节与验证

等字节 transfer 事件保留 1–1024 B 守恒约束；1 KiB 是展示包上限，不是 DMA burst 或每拍容量。FP32→BF16 FIXPIPE 使用 `kind:"compute"` 与 `metadata.dataMovement:true`，直接连接真实 FP32 L0C 源和 BF16 GM / L1 目的，输入输出分别计量，不构造 BF16 L0C 中间缓存。GM read / write 求和实际读 / 写范围；“全部搬运”与重复搬运按源字节计。普通算术 compute 不因读写数据就自动计为搬运。

同阶段的 A3 / 950 共享比较组。流量来自所选源码路径的显式事件，不是内存控制器、L2、带宽或性能测量。阶段各自的片上预留不能相加成同一时刻的占用；demo 时长也不能推导加速比。

在项目根目录执行：

```powershell
node scripts/build-kda-full.mjs
node --test test/kda-full-pregram.test.mjs test/kda-full-solve.test.mjs test/kda-full-recurrence.test.mjs
node --test test/execution-workflow.test.mjs test/execution-data-movement.test.mjs
```

专项测试覆盖公式与 BF16 边界、完整输出 / final state、固定容量、跨 chunk 所有权与 flags、GM 生产者匹配、真实 NZ 取数、不等字节 FIXPIPE、源 hash 和确定性回放。它们不替代设备数值正确性、硬件 profiler 或浏览器验收。

## 独立历史 profiler 导入

`examples/profiles/kda-h96-20261016.json` 使用 `sources/profile-history/kda-h96-20261016/kernel_details.csv`。原始 CSV、采集报告和源码哈希清单都保留在该本地档案。

原 CSV SHA-256 为 `69c602c42213824e29ca432d4f39dfb5dd7ca9b0e2a6630886f39830e5950453`。来源记录 `PROFILE_REPORT.md` 明确：2026-10-16（Asia/Shanghai），commit `384c092c6bc2f1ee7c9b2be8073250326fa97738`，Ascend910_9382，24 Cube / 48 Vector，B1/T8192/H96/D128/M64，BF16 输入和 FP32 initial/final state，CANN 9.1.0，Level0 profiler，1 个 warmup step、12 次记录。

默认取**第一个调用的 CSV 行窗口**：从首个 Step Id=1 开始，到 Step Id=2 之前，共 49 个 kernel。原 CSV 中 K2 的 Step Id 为空，导入保留 `step:""` 与原 `sourceRow`；不把空字段静默写成 1。可用严格 `--step 1` 筛选，此时只有 48 条并不含 K2。

首窗口原始 kernel duration 中 Pre-Gram 为 3.208504 ms，K2 为 2.027301 ms。导入器保留每个 kernel 的相对 start、duration、原始行号；`busyMs` 使用区间并集，`sumDurationMs` 另列，避免 Solve 的并发流重复计时。CSV 原始 timestamp/duration 单位为 us，输出统一 **ms**；epoch 小数先按整数纳秒求差再转 Number，避免丢失小数精度。

附件的 `source` 保留历史源码 SHA、与活跃源码的匹配状态、采集日期、设备型号和配置。这些区间不属于当前 950 代码，也不能证明当前 A3 与历史源码相同；`executionModelAssociation:null`、`tensorEvidence:"none"`，不生成 tensor 位置/字节测量。

`importProfiler` 是无 IO 的纯函数，支持 Chrome Trace 的 complete `ph:"X"` 事件（事件数组或 `traceEvents` 包装）和 CANN `kernel_details.csv`。Chrome 范围不自动等同 kernel；保留 `scope` / `category`。CLI 只读原数据，写独立的小 JSON。

```powershell
node scripts/import-profile.mjs --preset kda-h96-20261016
node scripts/import-profile.mjs --input trace_view.json --output profile.json --match kda
node --test test/profile-import.test.mjs
```

阶段生成器调用 `compileExecution(spec, hardware)` 验证依赖、读就绪、范围、容量与 1 KiB 传输守恒；硬件单元、容量与标签来自 `hardware/ascend-*.json`。通用模型的事件 / 引用上限见 [execution-model-contract.md](execution-model-contract.md)。该验证不替代 Ascend 实机 profiler 或内核正确性测试。