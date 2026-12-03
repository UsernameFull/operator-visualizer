# 本地运行结果查看器

双击 [index.html](index.html)。无需安装依赖或启动服务。选择 TileLang 并切换“910B3 实机”，筛选 add 可查看 6.180 µs 的内核区间。选择 Ascend 950 并切换 NPUSim，筛选 RV_VADD 可查看 16 次向量加法指令，再跳转到 PTO 第 61 行。可分享整个 HTML，也可只分享 [结果 JSON](results/)，由接收方在相同版本的页面里打开。芯片布局由仓库 hardware JSON 生成。

顶部总览展示完整采集范围。泳道按程序逻辑块或采集核排列，切换“聚焦区间”和“全局总览”保留原始记录选择。使用“事件详情”查看当前记录的 IR、硬件路径和缓冲区版本，窄屏可关闭详情抽屉。设置 `OPV_HTML_OUTPUT` 可将 `npm run run:build` 的单页输出到检出外文件。设置 `OPV_QA_DIR` 后运行 `npm run run:browser:pipeline` 将浏览器截图和观测写入指定目录。

滚轮以指针为中心缩放，拖动事件区平移。选择“选区”或按 Shift 拖动可标记时间范围。总览选框可平移，两端可调宽。当聚焦范围小于一个像素时，左柄在选框顶部、右柄在底部，中间区域拖动整个视窗。“复位”恢复本时间线的默认聚焦并清空选区。同步详情中的端点按钮可切换到另一条原始记录。

## 结果与证据

| 输入 | 验收结果 | 证据 |
|---|---|---|
| TileLang NPUIR / 910B3 | 16 个完整 tile；每 tile 的 GM 读 2048 B、写 1024 B、256 次 FP32 加法。第 26 行输出覆盖第一输入的 UB 字节区间 [0,1024)。 | [IR](evidence/tilelang/graph-sync.mlir) · [实机结果](results/tilelang.json) |
| Triton Ascend / 910B3 | 同样的完整 tile 计数。IR 含 blockify 循环、动态范围、条件填充和双缓冲地址。16 个 tile 的真实 launch 每逻辑块仅一次迭代，另用显式 launch 测试跨迭代复用。 | [IR](evidence/triton/graph-sync.mlir) · [结果](results/triton.json) |
| PTOAS 官方 A5 向量 TAdd / Ascend 950 | 单块 16×64，1024 个 FP32 输出逐项一致。核 0 有 257 条原始 trace 记录，其中 16 次 RV_VADD、2 次 MTE2 输入拷贝及 1 次 MTE3 输出拷贝可关联计算或搬运阶段。 | [实际编译的双入口 PTO IR](evidence/pto950/tadd.pto) · [同构建 trace](evidence/pto950/trace_core0.json) · [结果](results/pto950.json) |

910B3 实机记录来自物理卡 6 的 TileLang 采集，设备占用快照和数值验收在 [profiler 目录](evidence/profiler/)。CSV 原始第 5 条数据记录为 stream 47 / task 0 / add，持续 6.180 µs，设备对象与此前验收包 SHA-256 一致。配置只建立内核关联，其余记录可独立查看。910B3 页面借用 A3 代表核图作为结构参考，芯片拓扑不指示这次执行的物理 AIV 分配。

950 使用 ARM64 CPU、CANN 9.2.0、PTOAS 和 NPUSim。输入取自上游 PTOAS master 源包，SHA-256 为 9ccc216bf42c3e0723c1e0948c6f78e129df6e50b51d55a32d178deed9e4a978，路径为 test/tilelang_st/npu/a5/src/st/smoke/testcase/tadd。构建生成 kernel.o，与官方 launch.cpp 和 main.cpp 链接后仿真 f32_16x64；同一模块的另一入口未纳入关联。归档包含编译输入、二进制哈希、原始 SQLite DB、核 0 trace、实际输出、golden 和逐项对照。[PTOAS](https://github.com/hw-native-sys/PTOAS) · [构建哈希](evidence/pto950/build.sha256) · [校验](evidence/pto950/verify.txt)

此次 950 采集使用 Chrome trace 的微秒 ts/dur，displayTimeUnit=ns 是显示提示。以原始 MTE2 记录为例，4096 B / 0.7739393939393939 µs 转为 GiB/s 恰为其 memory_traffic_gb_sec 的 4.9289353863。原始记录、原始顺序及 displayTimeUnit 均可复查。

## CLI

在仓库根目录运行，要求 Node.js 18 或更高版本。下列命令写入当前目录的用户输出文件。

~~~sh
node run/cli.mjs graph --adapter hivm --in run/evidence/tilelang/graph-sync.mlir --config run/evidence/tilelang/graph.json --out graph.json
node run/cli.mjs capture --in run/evidence/profiler/task_time_20261203114125.csv --config run/results/tilelang-capture-config.json --out capture.json
node run/cli.mjs join --base graph.json --in capture.json --map run/evidence/profiler/links.json --out result.json
node run/cli.mjs check --in result.json
node run/cli.mjs graph --adapter pto-stage --in run/evidence/pto950/tadd.pto --config run/evidence/pto950/graph.json --out pto-graph.json
node run/cli.mjs capture --in run/evidence/pto950/trace_core0.json --config run/results/pto950-capture-config.json --out sim-capture.json
node run/cli.mjs join --base pto-graph.json --in sim-capture.json --map run/evidence/pto950/links.json --out sim-result.json
~~~

直接打开 capture.json 即可仅查看采集。join 省略 --map 时仅并列时间线。建立证据关联时，CLI 检查 IR、采集的 SHA-256 以及 build / target / launch。新采集的 manifest 由采集者根据构建和运行日志填写；字段是可核对的来源声明，不构成身份签名。

## 数据契约与覆盖

旧版独立采集仍可打开。若旧合并文件报告 `missing record-bound launch evidence`，请用上面的采集和 join 命令重建，或打开独立采集文件。没有 launch 绑定的记录保留在原时间线。画布的时间原点取完整时间线的最早原始值，鼠标悬停可查看；筛选后缩放可见区间，表格保留原始时间精度。

- **graph** 保存源码文本、摘要、前端、构建身份和程序节点。after 记录前驱 ID。HIVM 的 reads/writes 用 base、space、起始字节和字节数表示半开区间。原位更新保持物理地址，依赖保留前次定义。
- **timelines** 保存独立时钟。program 是逻辑顺序，单位 step；msprof 原始十进制时间字符串和 NPUSim 原始数值采用 µs。内核区间只含设备 ID 时 core 为 null。芯片图跨核仅作代表性示意。
- **links** 以 timeline ID 和原始 index 定位记录，以 event、stage、kernel 标明证据粒度。程序静态站点或建模事件使用源码位置；实测阶段只高亮阶段。存在多个同阶段来源时可逐个查看候选。
- **hardware** 是仓库 hardware 文件的 ID。查看器从其 views.cv 读取布局、单元和路由。执行结果不携带图形坐标。
- **IR 前端** 统一实现 ({bytes,path,options}) → {name,source,nodes,...}，注册到 cli.mjs 的 frontends，并通过同一 program / validate 接口。PTO 适配器对本次 A5 tload/tadd/tstore 用例按入口和 SSA 操作数构造逻辑依赖，物理 UB 地址由后续 pass 决定。其范围限于本用例中的静态操作。
- **HIVM 前端** 在容器中用 BiShengIR 2.0 的 bishengir-opt 真实解析两个裸 func.func 原件。它的 generic printer 负责方言、类型和 SSA 验证；本地解码器识别该 printer 的操作、区域、位置、操作数和属性，解释本次 rank-1 FP32、连续视图、整数和有限 affine 表达式、scf.for/if、load/store/vadd/vbrc、flag/barrier。原件可按已知摘要离线重用解析输出，其他原件通过 --opt /path/to/bishengir-opt 调用匹配工具。launch 需显式提供三维逻辑 grid、physical blocks 和 GM 分配长度。未知操作、动态标量、无定义读或越界会产生定位诊断。
- **尾块** 原始 4096 输入整除 256。fixture-tail 仅将编译时上界改为 4093，并由同一 native parser 重新验证，用于测试 253 元素尾块与两次条件填充。它没有对应的实机或仿真采集。

## 复验

适配器可在 graph.capabilities 声明 physicalRanges 和 representativeRoutes。节点保留前端 stage、block 和已知的 pipe，kind 使用 transfer、compute 或 sync，coreType 描述逻辑核类别。reads/writes 的 space 表示地址空间。投影器使用硬件目录核对每段的方向、类型与资源，只有整条通路都能唯一解析时才输出 paths。程序事件可展示一条代表通路；采集记录的阶段关联只显示逻辑阶段。PTO 用例没有物理字节证据，两项能力均为 false。

旧版 operator-run/1 可省略能力、节点类型与段类型。查看器从旧程序的读写范围识别字节证据，旧 PTO 示例中保存的示意路径不会触发物理高亮。

~~~sh
npm run run:build
npm run run:test
node scripts/check.mjs
node scripts/run-tests.mjs
~~~

浏览器脚本使用 Playwright Core 和已安装的 Edge。设置 PLAYWRIGHT_CORE 为机器上 playwright-core 的绝对模块路径后，运行 node run/browser-test.mjs。截图和日志见 [verification](verification/)。基线为公开 main 的 c60074fee103f10766c1d5ea8730002098b5360b。旧 IR 包的来源、编译器版本和两份原件摘要见 [原始验收报告](evidence/graph-sync-report.md)。

