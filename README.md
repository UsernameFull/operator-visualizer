# 算子执行过程可视化

**本地运行结果查看器**　直接打开 [run/index.html](run/index.html)，选择 TileLang、Triton 或 Ascend 950 PTO 样例，查看程序顺序、实测时间线和 IR。页面支持离线导入和导出结果 JSON。新版 CLI、数据契约及实机复现步骤见 [运行指南](run/README.md)。

## 既有 Execution DSL v3 工作流

原有 Agent Skill 支持从算子源码、伪代码或阶段表生成 Execution DSL v3 JSON，并引用仓库内置的硬件 ID。

[安装 Skill](https://github.com/UsernameFull/operator-visualizer/tree/main/skills/operator-visualizer) · [在线演示](https://usernamefull.github.io/operator-visualizer/) · [第三方许可](observable/src/third-party-notices.md)

在 Codex 中把下面这句交给 `$skill-installer`。安装后在新会话调用 `$operator-visualizer`。

```text
$skill-installer 从 https://github.com/UsernameFull/operator-visualizer/tree/main/skills/operator-visualizer 安装 operator-visualizer。
```

```text
$operator-visualizer 请建模并打开本机回放。目标是 Ascend A3，输入是 32 个连续 FP32 元素。
伪代码为 for i in 0..31: y[i] = max(x[i], 0)。
按一块 tile 建模，GM 读入 UB，Vector 计算后写回 GM。请把时长标为演示值，给我网页地址和可审阅的 JSON。
```

Agent 使用固定提交的共享引擎，由 Git 和 Node.js 24 LTS 准备依赖。源码、模型和构建产物存放在你的工作区，网页由本机回环地址提供。 [Agent 工作流与命令](skills/operator-visualizer/references/local-project.md)

这是一个 Observable Framework 应用，用事件依赖解释算子的搬运、计算、数据生命周期与缓冲复用。Observable 是唯一的页面、响应式运行和构建入口；普通 ESM 组件投影同一份事件计划，JSON 配置与显示逻辑分离。

首页通过“算子”和“方案”选择执行计划，默认打开 KDA 的 Ascend 950 完整流程。KDA 共有 8 个阶段，支持逐阶段切换和从头连播。每个阶段使用独立内存计划，通过显式 GM 结果交接。

| KDA 方案 | 阶段 | 模型范围 |
| --- | --- | --- |
| Ascend 950 | Pre-Gram → Solve / WU → K2 Recurrence | M64 / D128，两个 resident head 槽各两个连续 chunk |
| Ascend A3 | Pre-Gram → Solve / WU → K2 Recurrence | M64 / D128，两个 resident head 槽各两个连续 chunk |
| CUDA SM90（H200） | Prepare → Recurrence | 单 CTA，CHUNK16 × D128，FP32 初末态 |

6 个小算子方案均在 A3 上展开。Vector Add 支持双缓冲、单缓冲、原位复用与小 tile 四个方案，Exp 为双缓冲方案，Reduce Sum 按 tile 求和。Add 默认双缓冲为 3 × 4 KiB，小 tile 为 6 × 2 KiB，每输入均为 3072 个 FP32。两者的 GM 读取均为 24 KiB、写入均为 12 KiB，双缓冲 UB 固定分配分别为 24 / 12 KiB。

硬件组成、容量、通路及布局由 `hardware/*.json` 提供。执行 JSON 描述数据位置、字节范围和程序事件。Profile 页提供独立的历史实测时间线和本地导入。

在“硬件数据通路”下可选择四份演示。上游依据、字节口径和视图范围见[硬件单元清单](docs/hardware-inventory.md)。

| 硬件 ID | 演示 |
| --- | --- |
| `ascend-950` | 两路 AIV 各在 SIMD RF 中复用 decay，然后写回 UB |
| `cuda-sm90` | H200 一 warp FP32 加常量，经普通 LSU 读写全局地址 |
| `cuda-sm100-b200` | B200 单 CTA 的 TMA + 四条 `tcgen05.mma`，TMEM 写完整累加 tile，epilogue 回放一个 32×1 分片 |
| `cuda-sm103-b300` | DGX B300 的单颗 Blackwell Ultra GPU。单 CTA 在 `sm_103a` 上回放 BF16 MMA、TMEM 读回和 FP32 epilogue 的 32×1 分片 |

B300 视图采用 DGX B300 单颗 GPU 的 288 GB 额定显存。SMEM、RF 和驻留上限采用 CUDA Programming Guide 13.5 的 CC 10.3 规格。TMEM 采用 CUTLASS SM103 1SM 参考路径支持的单 CTA 512 列分配模型，按 512 列 × 128 lanes × 32 bit 显示 256 KiB。B300 的 TMEM 物理总容量和多 CTA 配额尚未验证。 [DGX B300 指南](https://docs.nvidia.com/dgx/dgxb300-user-guide/introduction-to-dgxb300.html#feature-summary) · [CUDA 13.5 表 33](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability) · [表 34](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-memory-information-per-compute-capability) · [硬件清单与 TMEM 分配出处](docs/hardware-inventory.md#nvidia-b300dgx-b300-单颗-gpucuda-sm103)

## 独立项目与源码快照

FlashKDA 的 26 个官方文件固定到 `refs/heads/dev_npu@212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2`。生成器和构建检查快照版本、逐文件 SHA-256、源码行锚点和阶段交接。MIT 许可适用于 FlashKDA 快照及页面显示的源码片段。快照内上游文档的相对链接以固定提交的完整上游目录为准。[上游提交](https://github.com/Ascend/FlashKDA/commit/212f0c6ed80ecd1efc26c6d75bfa473a34e9c9c2) · [快照清单](sources/FlashKDA/SNAPSHOT.json) · [FlashKDA MIT 许可](sources/FlashKDA/LICENSE)

独立可视化应用目前没有单列再许可授权。静态构建附有浏览器端第三方组件的完整版权及许可文本，页面导航可打开这些通知。[第三方许可](observable/src/third-party-notices.md)

CANN 架构和 API 查阅固定版本的官方文档及图片。历史 A3 Profile 的 49 条记录保留采集提交、相对计时和选取范围，可随项目构建。[CANN 官方参考](docs/references/README.md) · [历史采集出处](docs/profile-history.md)

## 启动与检查

Observable Framework 固定为 `@observablehq/framework` **1.13.4**，依赖由 `observable/package-lock.json` 锁定。建议使用 Node.js 24 LTS。在仓库根目录执行以下命令。

```powershell
npm --prefix observable ci
npm run dev
```

默认预览地址为 `http://127.0.0.1:3000/`；可通过 Observable 的 `--port` 参数选择其他端口。

```powershell
npm run check
npm test
npm --prefix observable audit
npm run build
```

`check` 递归校验 `examples/` 的执行计划和公开 Profile，并验证 FlashKDA 快照与阶段交接。`dev` 和 `build` 先校验并生成 Observable 附件。普通静态服务器可直接托管 `observable/dist/`，支持站点根路径和项目子路径，页面链接及附件使用相对路径。构建过程只处理静态素材。

## 页面

| 路径 | 内容 |
| --- | --- |
| `./` | 算子演示。KDA、Add、Exp、Reduce Sum 与四份硬件数据通路方案。 |
| `./profile.html` | 历史 A3 实测时间线。可导入本地 CSV / Chrome trace JSON 文件或粘贴文本。 |

播放器支持播放、暂停、倍速、时间拖动和事件跳转。Add 双缓冲的三个检查点为启动 **500 ms**、三路并行 **3300 ms**、最后写回 **9325 ms**，均为演示时间。在 3300 ms，MTE2 加载 tile 2、Vector 计算 tile 1、MTE3 写回 tile 0；这三份数据使用不同的固定槽，复用受生命周期依赖保护。

点击或悬停槽位可查看版本、tile、形状、字节范围、有效与保留空间及覆盖保护。事件检查器显示读写范围、依赖和依据。硬件图、时间线、槽位检查、事件详情和方案对比分为独立面板；默认只展开硬件图，其余按需展开。点击标题折叠，拖动面板标题调整顺序，也可使用标题右侧的上下移动按钮。面板排列与折叠状态保存在本机浏览器中，切换算子或重新访问时恢复；存储不可用时仍可正常操作。

页面采用白底、细边框、紧凑工具栏和彩色容量格。图始终画完整的硬件结构：左侧 GM / L2、上方紫色 AIC、下方两个绿色 AIV，该芯片的全部存储与计算单元，以及全部已登记的数据通路。某个阶段或小算子用不到的单元保持空闲卡片，用不到的通路保持虚线，都不隐藏、不缩小结构。每条通路在 `hardware/*.json` 里带 `bandwidth` 类别（Bytes/cycle，官方表格或标注来源的假设）；工具栏的“示意速度 / 按带宽比例”下拉切换移动点速度。带宽比例使用硬件文档中的官方值或演示假设，悬停通路可查看依据。`workspace.css` 与 `workspace-header.js` 管理页面壳，`workspace-panels.js` / `workspace-panels.css` 管理折叠与排序，`execution.css` 和 `profile.css` 管理各页内容。拖动移动原有面板 DOM，保留当前播放位置、选择与监听器；计算单元颜色和数据字节继续来自同一份事件计划。

## 代码结构

```text
operator-visualizer/
  examples/
    executions/                  Execution DSL v3：6 个小算子、8 个 KDA 阶段和 4 个数据通路方案
    profiles/                    独立的历史 kernel-profile 数据
  hardware/
    ascend-a3.json               Hardware DSL v1：单元、容量、连线与视图布局
    ascend-950.json
    cuda-sm90.json              CUDA SM90（H200）：HBM/L2、SMEM、RF、Tensor Core、TMA、LSU
    cuda-sm100-b200.json        CUDA SM100（B200）：独立 TMEM 与 tcgen05 路径
    cuda-sm103-b300.json        CUDA SM103（B300）：单卡 288 GB、单 CTA TMEM 分配模型
  scripts/
    build-execution-examples.mjs  开发时展开小算子算法、缓冲和依赖，产出纯 JSON
    build-kda-full.mjs            生成 A3 / 950 各三个完整默认阶段并校验 GM 交接
    kda-full/                    Pre-Gram、Solve / WU、K2 阶段生成器与共享构建助手
    cuda/                        CUDA SM90 KDA 阶段和 Blackwell 数据通路生成器
    import-profile.mjs           导入 kernel CSV / Chrome trace，保留来源与选择
    check.mjs                    统一校验硬件文档、执行计划与 profile
  observable/
    observablehq.config.js       Observable 配置
    prepare.mjs                  校验并原子写入 JSON 附件，保留 examples 子目录
    src/index.md                 算子与方案两级选择，KDA 阶段切换与连播
    src/profile.md               独立实测区间与本地导入
    src/workspace.css            紧凑双页面导航与选择区
    src/workspace-panels.css     可折叠、可拖动排序面板
    src/profile.css              Profile 页面样式
    src/components/
      hardware-model.js          硬件文档校验、视图继承与按执行内容选择视图
      execution-model.js         纯 JSON 校验、资源约束调度、字节所有权与时间采样
      execution-analysis.js      显式流量、重复搬运与逐事件差额；有效/待写显示投影
      execution-viewer.js        统一时间轴、槽位、事件检查与方案数量对比
      execution-workflow.js      阶段切换、连播与同阶段方案对比
      execution-workflow-model.js 校验 GM 端口生产者、dtype、shape、字节与切片覆盖
      workspace-header.js        共享工作区导航；页面壳样式位于 src/workspace.css
      workspace-panels.js        原生面板折叠、排序、本机状态与生命周期
      execution-topology.js      从实际事件提取搬运通路与计算读写关系
      execution-memory-grid.js   容量网格与槽位字节交集，保留不足 KiB 的精确范围
      execution-flow.js          搬运及计算读写的纯分包投影；颜色、方向与尾包来自事件范围
      execution-routing.js       存储卡片外的正交通路与等速逐包位置投影
      profiler-import.js         CSV / Chrome trace 只读适配器
      profiler-viewer.js         实测区间视图与本地文件导入
    src/_generated/              自动生成的硬件与执行 JSON 附件，已加入 gitignore
  test/                          执行所有权、硬件视图、示例语义与 profile 回归
  docs/                          事件契约、示例解释、源码与官方参考
```

通用事件模型与单阶段播放器不按 Add、Exp 或 KDA 名称加入算法分支。开发时生成器可以理解算法；模型只理解版本、槽位、读写范围、事件和资源，workflow 外层负责阶段导航。Observable `invalidation` 负责销毁旧组件并释放动画帧、定时器和监听器。

## Execution DSL v3

源配置为 `{version:3, kind:"execution", id, title, hardware, tensors, slots, versions, events}`。执行 JSON 只描述数据位置、字节范围与程序事件；硬件组成、容量、连线与布局全部来自 `hardware/<id>.json`。完整字段与采样契约见 [execution-model-contract.md](docs/execution-model-contract.md)。

| 字段 | 职责 |
| --- | --- |
| `tensors` | 稳定的数据身份、颜色、dtype 和整体 shape。 |
| `hardware` | 目标硬件文档 id；容量、格大小、片外标记与标签由该文档提供。 |
| `slots` | 固定预留的槽位、偏移、字节数；明确是逻辑分区还是源码显式地址分区/采集的物理分配。 |
| `versions` | tensor 的某个 tile 值及其在槽内的范围。初始版本在时间零就绪。 |
| `events` | `transfer`、`compute`、`sync`、`release`；包含显式 `after` 及读写/释放范围。 |
| `evidence` | 每事件区分 `source`、`official`、`assumption`、`measured` 依据及来源位置。 |
| `timeBasis` | 独立标记 `demo`、`estimate`、`measured`，不由来源类型隐式提升。 |
| `checkpoints` | 可选的通用跳转按钮 `{label,timeMs}`，由已编译 schedule 选取。 |
| `comparisonGroup` | 只有同语义、同 shape 的方案共享标识；不把 Exp / Reduce 当作 Add 优化方案。 |


Add / Exp 的整体 tensor 为一维总元素 shape，version 另保留 tile shape。Add 的比较组按算法、dtype 与总元素数确定，所以 3×4 KiB 和 6×2 KiB 可以比较；Reduce 每 tile 输出一个标量，改变 tile 数会改变输出数，其比较组继续区分 tile 数与 tile 大小。

`compileExecution(spec, hardware)` 根据依赖与资源独占建立确定的演示 schedule，并检查循环、容量、就绪前读取、并行冲突和破坏性覆盖。`sampleExecution(plan,timeMs)` 从任意时刻重新投影状态；前后拖动不累积填色，也不修改计划。

一个 transfer 事件搬运 **1–1024 B**，圆点与该事件的 tensor 颜色一致。尾包不足 1 KiB 仍为一个点，但只填实际范围。计算事件的输入输出大小独立：Add 每片各读取 A / B 256 B、写 C 256 B；Exp 读取一个输入；Reduce Sum 读取 4096 B、写一个 4 B FP32。Vector 不另计一块可容纳全部输入的内部缓存。

FP32 L0C → BF16 的 FIXPIPE 舍入会改变字节数，使用 `kind:"compute"`、`metadata.dataMovement:true` 的显式搬运计算事件，保留真实 FP32 源与 BF16 目的；不构造 BF16 L0C 中转缓存。这类事件和 transfer 一起参与流量贡献：GM read / write 分别求和实际读 / 写范围，“全部搬运”按源字节计数。`transferEvents` 仍只统计等字节包，`dataMovementEvents` 包含转换事件。

Vector、Cube 的输入输出连线也使用相同圆点。计算事件的每个读写范围独立按最多 1 KiB 分包，点的颜色、版本与偏移可悬停检查；同一路径错峰流动，最多四个点同时在途。`execution-flow.js` 从同一事件采样推导位置，支持暂停、回退与倍速。事件前 45% 展示输入、后 45% 展示输出，中间保留计算间隔；这是展示节奏，不代表精确硬件内部时序，也不改变事件依赖或数据提交时刻。

释放 `version` 只结束该值的生命周期，不回收固定 `slot`。浅色表示待写范围，实色表示已提交范围；覆盖期间底部浅色带表示新版本，提交后替换旧值。拷贝期间源仍保留，访问锁说明哪些范围暂不能读取/覆盖。固定分配与有效数据峰值分别统计。片上存储使用紧凑容量网格，每格 1 KiB，按槽位偏移排列；浅灰区域未绑定本任务的槽位，逻辑分区不声明实际物理地址。悬停和点击网格仍能检查版本与形状，32 B 预留、4 B 有效结果也只按实际范围填色。GM 槽位很多时在固定卡片内分页，播放不会自动翻页。

硬件图画出该芯片的全部数据通路：MTE2、MTE3、MTE1、FIXPIPE 与计算单元读写都固定在相应路径上，本执行没有用到的通路以虚线保留并标注名称，用到的通路点亮并显示移动点；同步资源只作为控制依赖显示，不画成数据线。搬运点按路径长度匀速前进，颜色仍对应 tensor。连线表示本实现使用的关系，几何走向不表示芯片布线或物理传输距离。

硬件文档在固定坐标系内声明 `units`（单元、容量、格大小、片外标记）、`views`（`groups` 核边框与成员、`memories` / `resources` 卡片位置、`links` 按 resource/from/to/kind 匹配的折线、标签位置及颜色）。每颗芯片只有一个完整视图；视图里的卡片不论本次执行是否用到都会被绘制，未参与执行的单元显示为空闲并标注"未使用"。`hardware-model.js` 校验文档并检查执行用到的每个单元与通路都在该视图中。`execution-topology.js` 始终从已编译事件提取实际关系，布局不能凭空添加数据通路，也不改变调度、占用或容量。字段详见 [执行契约](docs/execution-model-contract.md#hardware-document)。

`views.<name>.memories[id].display:"capacity-grid"` 启用容量网格；不配置时保留槽位卡片。计算单元的 `views.<name>.resources[id].color` 指定工作底色：默认 Vector 深绿、Cube 紫色，工作时白字，空闲时恢复浅灰绿；填色和文字状态只跟随当前事件，不改变几何大小。

方案对比列出显式搬运（含标记为 `dataMovement` 的转换计算）的 GM 读写、全部源字节、重复搬运、片上分配和各域有效峰值，并追溯到贡献事件。重复按相同源版本字节再次进入同一目标存储域计数，不推断不同版本的数值相等；它不自动表示这次搬运可消除。KDA 只比较同一阶段、相同逻辑边界的 A3 / 950 方案；不同 kernel 的片上预留不相加。演示时长只用于观察流水，不能由此计算实际加速比。小算子缓冲方案和边界说明见 [execution-examples.md](docs/execution-examples.md)。

## 数据生成与新增示例

在仓库根目录可重生成对应数据。

```powershell
node scripts/build-execution-examples.mjs
node scripts/build-kda-full.mjs
node scripts/cuda/build-cuda-stages.mjs
npm --prefix observable run prepare:assets
```

Profile 构建直接使用版本库内的公开样本。持有原始 CSV 时可按历史预设校验并重建样本。[本机复验与通用导入](docs/profile-history.md)

`prepare.mjs` 把 `hardware/*.json` 与 `examples/` 的目录结构写入 `src/_generated/`，自动发现新 JSON，和 `check` 共用验证入口；附件采用临时文件加重命名写入，避免预览服务读取空文件。同时由 `source-excerpts.mjs` 生成 KDA 源码片段附件，校验固定提交、实际文件 SHA-256 与逐行证据。缺失或不匹配的活跃源码使检查与构建失败。事件详情可展开代码，点击检查会暂停动画；对比方案独有事件也能只读检查。不要手改 `_generated/`。

为自己的算子建模时，将生成的执行 JSON 直接传给 `node scripts/operator-project.mjs check <执行.json>` 和 `node scripts/operator-project.mjs preview <执行.json>`。把多份执行 JSON 按阶段顺序传入即可校验交接和连播。预览命令自动读取内置硬件、构建页面并提供本机 URL。仓库内置演示在 `examples/executions/` 与 `scripts/check.mjs` 的目录声明中维护。 [执行 JSON 与本机预览](skills/operator-visualizer/references/local-project.md)

在项目根目录内，完整 KDA 的重生成命令是 `node scripts/build-kda-full.mjs`。专项测试包括 `kda-full-pregram.test.mjs`、`kda-full-solve.test.mjs`、`kda-full-recurrence.test.mjs`、`execution-workflow.test.mjs` 和 `execution-data-movement.test.mjs`，覆盖默认公式与舍入、四个 tile、完整输出 / final state、GM 交接、容量、所有权、回放和 FIXPIPE 不等字节计量。

用语义测试验证首次启动、稳态重叠、排空、未就绪读取、槽位复用和 seek 一致性，然后运行 `check`、`test`、`build` 并检查浏览器。计算规则、数据字节、未知容量或时长无法确认时，保留范围与假设说明。

## KDA、官方架构与实测范围

KDA 完整默认流程来自固定官方提交的 A3 与 Ascend 950 源码；同一算子在 CUDA SM90（H200）上另有两个阶段（kda-cuda-prepare / kda-cuda-recurrence），直接由 csrc/smxx/fwd_kernel1.cuh、csrc/smxx/fwd_kernel2.cuh 的 CUTLASS/CUTE 实现展开：一个 CTA、CHUNK=16 × D=128、TMA 装载与写回、mma.sync 的 L/Mqk/U/out/state，数据通路是 HBM/L2 → SMEM → 寄存器 → Tensor Core/CUDA Cores：所有算术单元只读寄存器，逐元素与 mma 都用同一条 SMEM ⇄ RF 的 LSU 通道；H200（Hopper/SM90）没有 TMEM，Blackwell 的 tcgen05 才引入，本地代码是 mma.sync，因此不建模。逐事件保留文件 / 行依据与源文件 SHA-256。Pre-Gram 生产 L、Rk / Rv、Qg / Kg、Aqk 与 decay；Solve / WU 完成对角求逆、coupling、W（BF16）和 U（FP32）；K2 包含两个 resident 槽各两个 chunk 的 D1–D4、残差、BF16 输出、FP32 state 更新与最终写回。初始 FP32 state 为显式外部输入。具体边界与源码证据见 [kda-event-evidence.md](docs/kda-event-evidence.md)。

A3 K2 的 S16、D1–D4 和残差通过 GM 交接；950 默认 K2 direct C/V 使用 UB→L1 和 L0C→UB。Pre-Gram 与 Solve / WU 仍保留 GM 边界；不能把 K2 的片上路径套用到其它阶段。每个阶段只展开所选默认分支与四个工作项，resident 槽不代表相邻实际 head。Pre-Gram 的两个 AIV 各负责同一 head 的一个完整 D128 chunk；K2 的两个 AIV 各负责同一 head 的一个 value64 半片。

所有执行时长为 **demo**，不是当前源码或设备的实测时序。Solve wide 的源码 UB 为 `[row,instance,lane]` 交错，图中按独立 instance 紧凑投影并保留 NC12 的完整预留预算；逻辑位置不表示物理地址，事件顺序不表示向量指令发射顺序。WU 的 FP32 L0C 半片读取按真实 CO1 NZ `[N/16,M,16]` 范围映射到 ND 目的，与 wide UB 的逻辑投影区别记录。其它配置、优化开关、实际寄存器分配与全工作负载的其它 block/head/chunk 不在当前流程内。

旧的两个 C/V 回归片段（`kda-a3-cv.json` / `kda-950-cv.json`）已删除：它们只覆盖一个 chunk 且止于 H0 phase2，完整阶段数据已由 `kda-*-pregram/solve/recurrence.json` 覆盖。

视图的 `width`/`height` 可以省略，画布按内容自动计算：不同芯片、不同阶段不要求同尺寸，排布按算法的数据流组织而不是固定网格。完整单元清单、视图范围及官方出处见 [hardware-inventory.md](docs/hardware-inventory.md)；`hardware/*.json` 定义每个芯片的硬件视图：单元、容量、格大小、片外标记、数据通路与视图布局都在这里。Ascend 容量与有向通路参考固定官方提交 `cann/asc-devkit@db86c75495b5d041b217977e24030960f4f2178e`；按已选范围略去 L2，网格表达已公开容量，不以空白架构图推测数据占用。固定版架构参考及上游文件校验和见 [CANN 官方参考](docs/references/README.md)。

BT 存储 Cube bias，FP / Fixpipe Buffer 提供随路量化及 ReLU 参数；当前 KDA 未显式使用这两个参数区，因此不构造活动流或占用。

历史 profile 来自 **2026-10-16 的 A3 Ascend910_9382**，不是当前源码或 950 的测量。附件保留输入文件 hash、设备、配置、调用选择、历史源码 hash 与当前匹配状态。发布附件保留相对计时和原始行号，省略本机路径、设备序号和绝对时戳。首调用窗口为 49 条记录，包含原始 Step 为空的 K2，不补写 Step 归属。实测 kernel 区间保持独立：不由 kernel 时长推断 tensor 位置、字节传输、寄存器占用或核内 C/V 重叠。并发区间按并集统计，不简单相加。导入支持本地文件或“粘贴 CSV / JSON”，均在浏览器的 Web Worker 解析。每次最多 20 MiB，选取时间最早的 5,000 条有效区间。重新导入或恢复样本会取消正在解析的请求，非法输入保留上一份可用记录。
