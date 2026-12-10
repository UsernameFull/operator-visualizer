# Ascend Profile Viewer

在浏览器中回放 Ascend 算子的指令、依赖和片上数据搬运，对照 CAModel 与真机 PMU 采集结果。随仓库提供可直接打开的 Ascend A3 Triton `attn_fwd` 样本。

## 本地启动

准备 Node.js 20.19+（20.x）或 22.12 及以上版本。在仓库根目录执行：

```sh
bun install --frozen-lockfile
node scripts/start-viewer.mjs
```

也可以用 `npm install` 安装依赖。打开终端打印的 URL。启动器绑定 `127.0.0.1`，从端口 3000 开始寻找空闲端口。按 Ctrl+C 停止。

打开自己的采集可运行 `node scripts/start-viewer.mjs --capture <批次目录或profile.json>`，也可以在「数据与溯源」中导入 JSON。多函数算子只需导入批次根目录的 `profile.json`。顶部先选择数据源，再选择包内函数；切换函数时沿用首页 URL。单函数数据只显示数据源选择框。

在「数据与溯源 → 诊断报告」预览当前函数的 PMU 指标、CAModel 指令热点和优化建议。多函数包可选择「全部函数」。点击「下载 Markdown」可保存包含指标依据和复测方法的报告。

## 可直接导入的采集 JSON

在页面顶部的数据源下拉框选择「GDN2 重采 · A3 Triton」或「TileLang 原始包 · 950 Flash Attention」即可打开随仓库提供的采集。GDN2 可在右侧选择八个内部函数。

| 平台和算子 | 回放包 | 采集内容 |
| --- | --- | --- |
| A3 · Triton GDN2 | [八阶段重采](examples/gdn2/profile.json) · [八阶段首次采集](examples/gdn2/first-capture/profile.json) | 每个包对应一次独立的采集批次，含八个函数的 CAModel 指令区间和真机 PMU。查看源码映射和片上回放时优先打开重采包。 |
| 950DT · TileLang Flash Attention | [原始时间线](examples/tilelang_flash_attention/profiles/profile.json) | 872 条板端指令区间，附独立采集的 MemoryDetail 和 CAModel 端口波形。全流水采集报告了丢数。 |
| 950DT · TileLang 地址探针 | [地址回放](examples/tilelang_flash_attention/profiles/address-run/profile.json) · [K 的 L1 读取](examples/tilelang_flash_attention/profiles/l1-k-read/profile.json) | 分别查看地址诊断运行和针对 K 的 10 条 L1 读取记录。 |
| 950DT · TileLang MTE2 | [MTE2 复采](examples/tilelang_flash_attention/profiles/mte2-recheck.json) · [单 block 对照](examples/tilelang_flash_attention/profiles/mte2-block-control/profile.json) | 单 block 对照包有 200 条 MTE2 区间；每个包使用本次运行的周期原点。 |

下载任一回放包，在页面中选择「导入自定义 JSON」。也可运行 `node scripts/start-viewer.mjs --capture examples/gdn2/profile.json`，在首页切换 GDN2 函数。TileLang 的[多 block 与单 block 对照统计](examples/tilelang_flash_attention/profiles/mte2-block-control/comparison.json)和[地址采集数值校验](examples/tilelang_flash_attention/profiles/address-run/reference-check.json)供核对实验结果。

## 导入采集目录

### TileLang Ascend Flash Attention

在 Ascend 950DT 上验证的 MHA 前向使用 BF16 输入、float32 输出、序列长度 4096、head dimension 128。
运行 `node scripts/start-viewer.mjs --capture examples/tilelang_flash_attention/profiles/profile.json` 可打开本次采集。
本例用 TileLang 0.1.16 的 `target="pto"` 生成原生 PTO MLIR。芯片页显示编译器在六个片上存储区分配的缓冲区和半开字节地址区间。点击泳道指令可定位 MLIR，有 TIR 源位置时可切换到 TileLang Python。例如设备 PC `0x1200408032ec` 对应 `kernel.mlir` 第 257 行和 `core.py` 第 86 行，K 的 L1 三个槽起点为 `0x00000`、`0x08000`、`0x10000`。内存页可切换到地址回放、MemoryDetail 带宽和 CAModel 端口波形。

使用 `?view=chip&cycle=48` 可定位到这次采集的 K 读取。MTE1 在 [33, 2335) cyc 执行 `pto.mte_l1_l0b`，从三个候选地址中的一个读取 32 KiB。候选地址可在指令详情和地址×时间视图查看。950 和 A3 的芯片视图都用圆角小槽显示数据，第 48 周期时 L0B 按搬运进度填充了 213 B。相同目录下的 `mte2-recheck.json` 是同一二进制的独立 MTE2 真机采集，含 Q、K、V 写入 L1 的记录，自带周期原点。

重新采集所用的 TileLang 示例来自 [tilelang-sunrise 268bc2d](https://github.com/tile-ai/tilelang-sunrise/tree/268bc2de0eacdc901decdb2185d21d5d22a3bb0d/examples/ascend/flash_attention)。在加载 CANN 和 TileLang 的 Linux 环境中运行以下命令。`FA` 指向该示例目录。

```bash
export PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:${PYTHONPATH:-}"
python examples/tilelang_flash_attention/run_mha.py "$FA" --capture-dir "$PWD/pto-build" --check
export TILELANG_CACHE_DIR="$PWD/pto-build/cache"
msprof op --kernel-name=main_kernel --launch-count=1 --aic-metrics=InstrTimeline --output="$PWD/timeline" "$(command -v python)" examples/tilelang_flash_attention/run_mha.py "$FA"
msprof op --kernel-name=main_kernel --launch-count=1 --aic-metrics=MemoryDetail --output="$PWD/pmu" "$(command -v python)" examples/tilelang_flash_attention/run_mha.py "$FA"
```

将 `TIMELINE`、`PMU` 指向对应的 `OPPROF_*` 子目录。工具首先用保留的 MLIR 字节级复现设备 ELF，然后离线替换单个 PTO 操作，以同函数的流水指令序列验证行号。分配合并前的 TIR 提供搬运和向量作用域的源位置，编译器分配日志和操作数大小共同确定固定槽位。

采集器还会在最终设备 TIR 的副本上标记保留了源码行号的语句，单独生成 PTODSL 和 MLIR。只有去掉标记后两份文本都与原编译结果一致，才会导出语句对应的 MLIR 行。在当前 Flash Attention 数据包中，`core.py` 第 130 行的 `S.vexpdif` 对应 MLIR 第 1888 行。源码视图的“关联 MLIR”列出同一语句生成的所有已验证行。真机时间线以实际采集到的 VF 指令为单位。

```bash
python tools/tilelang_pto_pc.py --mlir pto-build/kernel.mlir --elf "$TIMELINE/dump/aicore_binary.o" --output pc-map.json
python tools/import_tilelang_device.py --trace-dir "$TIMELINE" --pmu-dir "$PMU" --soc Ascend950DT_9582 \
  --pto-build pto-build --pc-map pc-map.json --output profile.json
```

如保留了该次启动的设备实参，导入时加 `--launch arguments.json`，即可从启动 ABI 和同构建 TIR 恢复 GM 张量名和分配大小。缺少实参时，芯片页仍显示指令可确认的 GM 张量名、读写方向和进度，并将分配大小标为未知。

日志报告通道丢数时加 `--data-loss`。本次 Core 0 采集得到 872 条指令区间，其中 834 条有已验证的 MLIR 位置。循环的动态槽位缺少迭代证据时，详情列出候选起点。可通过 `--memory-wave /path/to/core0_wave.vcd --wave-elf /path/to/simulator/dump/aicore_binary.o` 附加同一 ELF 的 CAModel 波形。仿真启动器 `examples/tilelang_flash_attention/replay.cpp` 使用零初始化输入，波形按独立仿真时钟统计端口读写使能周期。

如需确定单次搬运实际使用的轮转槽位，用 `python tools/collect_tilelang_addresses.py profile.json --list` 列出可测操作，再用原输入、设备 ABI 和同一份 PTO 构建运行板端探针。新包可以直接在芯片页打开。[TileLang 真机地址采集](references/tilelang-addresses.md)

本例的地址重采包可用以下命令打开。在新时间线的 4,685 cyc，K 从 L1 偏移 `0x08000` 读往 L0B。此次搬运大小为 32 KiB，按指令进度折算，目的槽已填充 16 KiB。原始逐次读回值和各搬运点的覆盖统计分别在同目录的 `addresses.csv` 和 `coverage.json` 中。

```sh
node scripts/start-viewer.mjs --capture examples/tilelang_flash_attention/profiles/address-run/profile.json
```

### 通用 CANN 采集


从算子代码开始时，先按 [算子采集指南](references/operator-capture.md) 准备运行器。采集入口在目标 CANN 环境中分别运行板端 PMU 和 CAModel，生成可导入的 `profile.json`。

使用 Python 3.9+，将一个算子的原始采集目录转换为查看器 JSON：

```sh
python tools/import_capture.py ./capture --output ./profile.json
```

在「数据与溯源」→「导入自定义 JSON」中选择生成文件，点击「执行推算并渲染」。已安装 Skill 时可直接说“打开我的采集目录，查看流水线和 PMU”。

- **指令**：支持 `coreN.cubecore0`、`coreN.veccore0`、`coreN.veccore1` 的 CAModel Chrome trace（`.json`）和单周期日志（`.instr_log.dump`）。同一组中优先使用 JSON 的起止时间；dump 显示时间点。保留原始时钟偏移和未识别的流水线计数。
- **真机 PMU**：读取 `PipeUtilization.csv`、`ResourceConflictRatio.csv`、`Memory.csv` 和 `L2Cache.csv` 中可用的表。流水线汇总默认取编号最小的 Block，可用 `--block N` 指定。板端等待比例使用冲突表；GM 汇总带宽由字节数与该 Block 的统计周期推算。
- **运行选择**：同目录或同一采集根下的 `sim/` 和 `device/` 可直接导入。其他目录结构或存在多次运行时，用 `--list` 查看候选，再用 `--trace-dir PATH --core N --pmu-dir PATH` 指定对应数据。只看一类可用 `--only trace` 或 `--only pmu`。不同采集的指令仿真与板端统计各自保留时间基准。
- **元数据**：从 `OpBasicInfo.csv`、`sim.log`、`device.log`、编译信息及 CSV 中的周期与耗时读取可用字段。缺失时可以显式提供 `--kernel NAME --soc SOC --freq-ghz GHz`。
- **源码和内存**。采集器可从同构建的调试缓存导出源码映射，导入器可通过 `--source-map` 读取已有映射。原有 `pc-lines.json`、`triton-source.json` 和 `compilerDump.json` 格式仍受支持。导入时自动解码可验证的片上搬运；只有方向或候选地址时显示访问提示。所需编译产物见[算子采集指南](references/operator-capture.md)。

## 本地验证

在安装依赖后运行以下命令，可检查类型、生产构建、查看器回放和采集导入。回归测试使用随仓库提供的示例，可在没有 NPU 的机器上执行。

```sh
npm run lint
npm run build
npm test
python -m unittest discover -s tests -p "test_*.py"
```

## 安装为 Codex Skill

在已安装依赖的仓库根目录执行对应命令，将整个仓库链接到当前用户的技能目录。保留仓库目录即可持续使用，代码更新会直接生效。

**Windows PowerShell**

```powershell
$skillsDir = Join-Path $HOME '.agents/skills'
New-Item -ItemType Directory -Force -Path $skillsDir | Out-Null
New-Item -ItemType Junction -Path (Join-Path $skillsDir 'ascend-profile-viewer') -Target (Get-Location).Path
```

**macOS 或 Linux**

```sh
mkdir -p "$HOME/.agents/skills"
ln -s "$PWD" "$HOME/.agents/skills/ascend-profile-viewer"
```

在新的 Codex 会话中输入：

```text
$ascend-profile-viewer 打开 attn_fwd，查看 Block 0 的 Cube 等待占比。
```

要分析自己的算子，将请求中的样本名换为兼容 bundle 的文件路径。手动导入时选择「数据与溯源」→「导入自定义 JSON」→「选择 JSON 文件」→「执行推算并渲染」。采集字段和推算结果的解读方式见 [SKILL.md](./SKILL.md)。
