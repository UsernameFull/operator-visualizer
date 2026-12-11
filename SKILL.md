---
name: ascend-profile-viewer
description: Use when collecting or reviewing Ascend operator profiles with TileLang Ascend PTO, Triton, CAModel traces, real-device PMU, source mappings, or on-chip memory replay.
---

# Ascend Profile Viewer

## 从算子开始采集

收到源码、上游链接或运行入口并被要求采集时，按[算子采集指南](references/operator-capture.md)从真实前向跑到页面验收。固定源码版本和输入，验证数值，列出实际运行的 kernel 和 launch。自动为每个阶段选代表实例，在同一设备上顺序采集真机 PMU 与 CAModel 区间。把输入、命令、编译缓存、原始数据和结果归档到用户项目的新批次目录，远端临时目录与这批数据对应。

对 TileLang Ascend PTO，在同一构建上分别采集真机 InstrTimeline 和 MemoryDetail，保留原生 MLIR、设备 ELF、TIR 源位置和分配日志，再用 `tools/import_tilelang_device.py` 打包。按实际 Python 文件和函数核对上游版本，独立 CAModel 端口波形附上对应 ELF。[TileLang 采集入口](README.md#tilelang-ascend-flash-attention)

需要片上回放时，先检查实际工具版本、原始指令字段和丢数日志。按[真机地址采集指南](references/tilelang-addresses.md)对每个设备入口列出待测操作，以相同输入和 ABI 采集全部支持的 DMA、FixPipe 和 Cube 动态操作数。逐项区分探针实测地址、编译固定范围、顺序推算、动态候选和 VF 静态覆盖。交付地址实采的 `viewer.json`，VF 站点使用包内诊断 IR 的行号。逐类抽查源端、连线、目的端和未定位提示，保留覆盖报告中的缺项。

950 的原生 VF 含 UB 读写时，继续用 `tools/collect_tilelang_vf_addresses.py` 采集内部访存，输入上一步的 `viewer.json`。保留原核和诊断核的输出摘要，逐站检查已读回次数和跳过原因。在 VF 指令区间内回放，核对芯片图中两侧 UB 的物理槽位和已写字节数。操作步骤见[真机地址采集指南](references/tilelang-addresses.md#vf-内部-ub-读写)。

对 Triton 采集保留同构建的调试信息、Python 源文件和摘要。通过通用采集器生成源码映射，按可解码的 DMA 地址和字节范围生成片上回放；已有匹配归档可直接导入。遇到缺失项先尝试同批次的导出或匹配缓存，再逐阶段报告仍无法映射的范围。普通算子接入使用启动参数、批次清单和数据包。实际发现的共性导入或显示缺陷应在共享入口修复并回归。

## 全量采集和颜色语义

要让片上 tensor 按用途着色，必须把同一构建的指令时间、地址、编译分配和源码语义放进同一个 profile。只有 CAModel 的 `pc`、`Src/Dst` 和 `process_bytes` 时，只能得到搬运范围，无法恢复 `gate`、`up`、中间结果等 tensor 身份，已写入但身份未知的区域应显示为灰色。

完整要求、命令模板、profile 字段和验收清单见[全量采集规范](references/complete-capture.md)。采集前先固定源码版本、输入 shape、dtype、stride、seed、launch ABI 和编译缓存，并记录 kernel 名称、SoC、频率、ELF、IR 与源码的 SHA-256。CAModel 时间线、真机 PMU 和地址探针可以分别运行，但必须使用同一构建和同一 ABI，profile 中明确各自的时间原点和数据来源。

导出前检查每条 DMA 是否有有界的 GM 分配和片上区域，片上访问是否带稳定的 buffer 或 tensor ID、方向、偏移和字节数，PC 是否能映射到 IR 与源代码。缺少这些字段时先补采或补充编译导出，再生成 JSON。不能按物理地址或 UB bank 推断 tensor 颜色。

## 启动查看器

1. 定位本文件所在的 Skill 根目录。用户给出的相对数据路径按用户的工作目录解析。
2. 使用 Node.js 20.19+（20.x）或 22.12 及以上版本。从任意目录执行 `node "<Skill 根目录>/scripts/start-viewer.mjs"`。首次缺少依赖时，在 **Skill 根目录** 执行 `bun install --frozen-lockfile`，也可使用 `npm install`，然后重新启动。
3. 打开启动器输出的本机 URL，将地址提供给用户。默认展示随包的 `attn_fwd_a3_bundle.json`。用户要交互查看时保持服务运行。
4. 展示采集结果用 `node "<Skill 根目录>/scripts/start-viewer.mjs" --capture "<批次目录、单阶段目录或 JSON 文件>"`。多函数算子交付批次根目录的 `profile.json`。打开首页或通过「数据与溯源 → 导入自定义 JSON」导入整个包，再用数据源右侧的函数选择框逐个查看。分享首页 URL 和函数名。单函数包只显示数据源选择框。
5. 在浏览器逐阶段核对算子、活动子核、指令数、可点击的耗时及 PMU。点有映射的计算或 DMA 指令，核对实际高亮的 Triton 文件、行号和文本；沿时间轴检查同一地址写前、写中、完成和回拖时的字节数。保存实点样例、覆盖情况、截图与本地 URL。只有 PMU 或没有行表的阶段按实际数据验收。

## 读取采集结果

- 在泳道图选中指令，用核、PC 和时间定位本次执行；同步线与读写依赖线均可点选。查看内存占用时记录回放时刻，检查对应槽位和搬运方向。
- 从指令详情读取 CAModel 的同一子核、同一 PC 累计开销，报告时注明累计范围。查看单次指令时使用泳道起止时间。
- 从「PMU」选择 Block，按具体子核读取真机等待与冲突占比，注明 Block、子核、指标和单位。「—」表示该项缺少采集值。内置样本可用 Block 0 的 AIC Cube 等待占比 27.54% 核对。
- 芯片槽位的动态占用、读写依赖和回放利用率由 trace 与可用编译信息推算。将这些结果标为推算，保留对应时刻或指令，区分真机 PMU 与模拟器采集。

## 使用原始采集目录

用户提供目录时，使用 Python 3.9 或更新版本，从任意工作目录运行：

```text
python "<Skill 根目录>/tools/import_capture.py" "<采集目录>" --output "<输出目录>/profile.json"
```

打开生成的 JSON 并确认页面数据源已切换。若发现多份采集，先使用 `--list` 展示候选，只选择属于同一工作负载的 `--trace-dir` 和 `--pmu-dir`。若用户只想看其中一种，可用 `--only trace` 或 `--only pmu`。缺少身份或频率元数据时从采集环境确认 `--kernel`、`--soc`、`--freq-ghz`。没有单条耗时的 dump 在泳道上显示为时间点。可选编译导出与目录布局见 README 的“导入采集目录”。

### 补全内置 attention 样本

`tools/import_attention_capture.py` 专用于随包 FP16、32×128×128 的 Triton `attn_fwd`。要补全同配置样本时，先把内置 JSON 复制到新的输出路径，再执行以下命令。脚本会就地更新目标 JSON。

```text
python "<Skill 根目录>/tools/import_attention_capture.py" "<采集目录>" "<输出副本.json>"
```

必需的 trace、编译日志、板端 CSV，以及可选的 PC 级统计输入见脚本顶部说明。其他算子可直接导入兼容的 bundle；只有原始采集数据时，先核对其格式和所需的算子映射。
