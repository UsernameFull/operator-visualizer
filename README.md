# Ascend Profile Viewer

在浏览器中回放 Ascend A3 和 950 上的 Triton、TileLang 算子。选中泳道里的一条指令，可以查看耗时和依赖，跳到对应的 IR 或 Python 源码，并在同一时刻查看 GM、L1、L0 和 UB 的数据搬运。仓库包含查看器、采集工具、可安装的 Skill 和可直接打开的采集包。

![Ascend Profile Viewer 示例](assets/ascend-profile-viewer-example.png)

## TODO

- [ ] 支持 AscendC / CatLASS 算子采集、时间线解析和 C/C++ 源码映射
- [ ] 完善按 Block 查看，支持按 Block 筛选、独立回放和指标对比
- [ ] 展示跨 Block 通信和同步依赖，关联发送端与接收端
- [ ] 展示跨卡通信，支持设备间时间对齐以及链路、带宽和时延信息
- [ ] 支持多次采集结果对比和性能回归分析
- [ ] 支持大规模采集包的按需加载、过滤和搜索
- [ ] 统一 CANN、CAModel、PMU 等数据源的时间对齐和来源标记

## 本地启动

回放已有 JSON 只需 Node.js 和浏览器。使用 Node.js 20.19+（20.x）或 22.12 及以上版本，在仓库根目录运行：

```sh
bun install --frozen-lockfile
node scripts/start-viewer.mjs
```

也可以用 `npm install` 安装依赖。打开终端打印的本机 URL。默认加载 `_attn_fwd`，按空格播放或暂停。顶部数据源选择框的 **Example** 中还有 CAModel + 编译表演示、GDN2 和 TileLang Flash Attention。

## 自带采集

| 数据 | 可以查看的内容 |
| --- | --- |
| [Triton · attn_fwd](attn_fwd_a3_bundle.json) | Ascend910B3 的 CAModel 指令区间、源码映射和真机 PMU，可逐 Block 查看等待和冲突指标。 |
| [Triton · GDN2](examples/gdn2/profile.json) | 一个 JSON 包含 8 个内部函数。在数据源右侧选择函数，检查该阶段的指令耗时、片上读写和源码位置。 |
| [TileLang · 950 Flash Attention](examples/tilelang_flash_attention/profiles/profile.json) | Ascend950DT 的地址实采时间线，含 1,206 条指令区间、144 条由分支 PC 和地址读回直接定位的区间，以及 78 个 VF 内部 UB 访存站点。采集工具报告了丢数。 |

泳道上的同步线和读写依赖线可点击。芯片页按指令进度回放各槽位已写入的字节，搬运沿用张量颜色。在「数据与溯源 → 诊断报告」可查看有数据支撑的热点、优化建议和复测方法，并下载 Markdown。真机 PMU、仿真耗时和片上占用推算各自标明来源，具体覆盖取决于导入的采集包。

## 导入采集目录

已有查看器 JSON 时，点击「数据与溯源 → 导入自定义 JSON」选择文件。也可在启动时传入 JSON 或含有 `profile.json` 的批次目录：

```sh
node scripts/start-viewer.mjs --capture examples/gdn2/profile.json
```

已有 CANN 原始采集目录时，用 Python 3.9+ 转换。目录含多次运行时，先用 `--list` 查看候选，再用 `--trace-dir`、`--core`、`--pmu-dir` 选定数据。

```sh
python tools/import_capture.py ./capture --output ./profile.json
node scripts/start-viewer.mjs --capture ./profile.json
```

### Triton Ascend

从上游算子开始采集时，在具备 CANN、Triton 和目标设备的环境中固定源码、输入和编译配置，运行数值校验。按 kernel 分别采真机 PMU 和 CAModel 指令区间，并用匹配的设备 ELF、调试信息和编译缓存建立源码映射。[算子采集指南](references/operator-capture.md)

### TileLang Ascend Flash Attention

在目标设备采集 InstrTimeline 和 MemoryDetail，保留对应的 PTO MLIR、设备 ELF、TIR 和编译分配日志。动态槽位可通过地址探针定位，VF 内部 UB 读写可用访存站点读回补全。归档记录探针运行的时间基准、地址覆盖和丢数情况。[地址与 VF 采集步骤](references/tilelang-addresses.md) · [Flash Attention 示例运行器](examples/tilelang_flash_attention/run_mha.py)

同一构建的地址、分配范围和源码语义共同确定张量身份。需要按用途着色、核对片上占用时，可按规范逐项检查采集包中的证据。[全量采集规范](references/complete-capture.md)

## 安装为 Skill

安装依赖后，将仓库根目录链接到用户技能目录，链接名为 `ascend-profile-viewer`。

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

在新的技能会话中输入「用 ascend-profile-viewer 打开 GDN2，查看 diag_solve 的指令、UB 占用和真机 PMU」。[Skill 入口](SKILL.md)

## 开发验证

```sh
bun run lint
bun run test
python -m unittest discover -s tests
bun run build
```

前端和导入测试直接读取随仓库发布的样例。要同时验证历史 TileLang 采集之间的差异，将 `TILELANG_TEST_CAPTURE_DIR` 指向含原始 `profile.json`、`address-run/`、`mte2-recheck.json` 和 `l1-k-read/` 的本地测试批次目录。生产构建输出在 `dist/`。
