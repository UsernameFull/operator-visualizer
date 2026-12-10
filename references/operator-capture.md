# 按 attn_fwd 的方法采集算子

板端 `msprof op` 采集 Block 和子核的流水线统计。CAModel 仿真单独运行，采集逐条指令的 PC、流水线和起止时间。两者使用同一算子、输入与编译配置，各自保留时间基准。

## 准备工作负载

1. 从用户给的上游版本和正常入口跑一次完整调用。固定 commit 或本地源码摘要，记录实际后端、编译后的 kernel 名、调用顺序和参数。通过运行记录、编译缓存与上游测试确认实际执行的实例。在目标主机或容器加载 CANN 和 Triton，核对 SoC、设备和 `msprof op` 版本。若远端不能获取源码，上传同一版本的本地快照。
2. 准备一个可执行的 Linux 启动脚本，例如 `run-board.sh`。固定 shape、dtype、seed、grid 和编译选项，在真机上与独立参考实现比较，保存容差与最大误差。采集时同步设备；有原地写入的算子每轮恢复输入状态。
3. 两次运行调用同一目标 kernel。板端绑定物理卡而仿真使用逻辑设备 0 时，可分别提供启动脚本。将运行参数、源码、编译缓存和数值验证记录保存在本次归档；可取到板端和仿真二进制时，记录并比较 SHA-256。
4. 本地以用户项目中的独立批次目录保存源码、启动器、日志、截图和数据，远端使用对应的独立工作目录。各阶段共用预热缓存和输入。调试重编译另用缓存目录，复用原来的 autotune 配置。编译时记录实际 Python 源文件路径、SHA-256 及可复现的编译参数。

## 采集与打包

以下命令在目标环境执行，需要 Python 3.9+。设置 `SKILL_DIR` 为目标环境中的 Skill 根目录，`KERNEL` 为编译后的算子名，`SOC` 为该次实测的 SoC，`RUN_ID` 为新批次名。远端只需能访问仓库的 `tools/`，查看器可以留在本机。

```bash
python "$SKILL_DIR/tools/collect_capture.py" \
  --kernel "$KERNEL" --soc "$SOC" \
  --runner ./run-board.sh --sim-runner ./run-simulator.sh \
  --output "./captures/$RUN_ID"
```

共用启动器时省略 `--sim-runner`。`--core N` 选择仿真核组（默认 0），`--block N` 选择板端汇总的 Block（默认采集到的最小编号）。分别记录两者的编号。

| 阶段 | 采集与核对 |
| --- | --- |
| 真机 | `msprof op` 按 kernel 过滤，`--launch-count=1`，请求 `PipeUtilization,ResourceConflictRatio,Memory,L2Cache`。在 `device/` 的本次 `OpBasicInfo.csv` 核对名称、设备与频率。缺失的指标按未采集处理。 |
| CAModel | `msprof op simulator --soc-version=… --kernel-name=… --launch-count=1 --dump=true`。查看 `sim/OPPROF_*/simulator/coreN.<子核>/trace.json` 的 `ph="X"`、`ts`、`dur`、`args.pc_addr` 和流水线。混合算子检查参与的 AIC/AIV，纯 Vector 算子只检查活动 AIV。 |
| 归档 | 保存 `device/`、`sim/`、`commands.json`、`device.log`、`sim.log`。入口从选定的逐子核区间 trace 和板端 CSV 生成 `profile.json`。 |

## UB 张量范围

在原算子的 BiSheng 编译命令中打开 `--enable-memory-display=true`，保留同一输出目录的 `kernel.o` 和 `memory_info_aiv.json`。用 `python tools/capture_ub_plan.py --report memory_info_aiv.json --compiled-elf kernel.o --profiled-elf <本次采集的aicore_binary.o> --output <选定trace目录>/ub-plan.json` 校验机码与入口，之后按常规流程打包。编译表的 offset 以字节计，extent 以位计。查看器按每个核的首次至末次已观测访问推算物理范围的驻留区间，合并同址同尺寸别名，跳过归属有歧义的交叠范围。槽位中的浅色表示推算占用，实色表示有字节证据的写入。

## 多阶段前向与进度

根据那一次前向的真实调用生成 `stages.json`。每个条目有唯一的 `id` 和精确的编译符号 `kernel`。重复 launch 记录所选实例、总数、grid 和配置；默认采集第一个匹配的 launch。若需另一个配置，让启动器选择该实例，保留相应输入和数值校验。按代表实例解释结果，完整前向耗时另用端到端计时。

```json
{"stages":[
  {"id":"prefix","kernel":"prefix_kernel","launch":"1/1"},
  {"id":"update","kernel":"update_kernel","launch":"1/4"}
]}
```

```bash
python "$SKILL_DIR/tools/collect_capture.py" --stages stages.json --soc "$SOC" --runner ./run-board.sh --sim-runner ./run-simulator.sh --output "./captures/$RUN_ID"
python "$SKILL_DIR/tools/collect_capture.py" --status --output "./captures/$RUN_ID"
```

各阶段顺序运行并写到 `capture/<id>/`。可在条目内设置 `runner`、`sim_runner`、`source_map`，或设置 `debug_cache`、`source`、`source_sha256` 和可选的 `source_debug_path`，文件路径相对清单目录。查询进度时用只读的 `--status`，结合各阶段最新日志确认当前进程、完成数量和报错。已完成阶段可直接预览；部分失败时保留数据，修复后再打包相应阶段。

批次全部完成后，采集器按清单顺序生成根目录的 `profile.json`。包内的 `label` 是数据源名称，`stages` 中的每项包含函数标识 `id` 和完整采集 `profile`。可在清单中设置 `label` 或在采集命令上指定 `--label`。已有各阶段 JSON 的批次用同一清单和 `--finalize-only` 即可合包。用户导入或导出一次即可取得整个算子。

## 缺少区间 trace 时

先核对 `sim.log` 中的 kernel、解析是否成功以及子核摘要，再查找各个子核自己的 `trace.json`。保存同批次的 `dump/`、`aicore_binary.o`、`pc_start_addr.txt` 和 `simulator/visualize_data.bin`（如已产生）。只取 `*.instr_log.dump` 得到的是单周期戳。

若只有原生 dump，检查本版本 `msprof op simulator --help` 的离线解析选项。在支持 `--export` 的版本中，使用本次的 dump 目录和新的解析输出目录：

```bash
msprof op simulator --soc-version="$SOC" --export="$DUMP_DIR" --output="$EXPORT_DIR"
```

将选定的一套区间导出保存在该批次 `sim/<导出批次>/simulator/coreN.<子核>/trace.json`，再运行 `collect_capture.py --finalize-only --kernel "$KERNEL" --soc "$SOC" --output "./captures/$RUN_ID"`。它会复用已有板端结果。如果仍无法取得区间，可用通用导入器单独生成点事件视图，注明单条指令时长未采集。

## 可选数据与页面验收

- **Triton 源码映射。** 采集器支持 `--debug-cache <调试缓存> --source <同版本内核.py> --source-sha256 <编译时记录的摘要>`。它在打包时调用 `capture_source.py`，使用本次核组、ELF、加载基址、DWARF 和带 loc 的编译 IR 生成映射。调试缓存需包含对应的符号和 MLIR 工件；工具依赖见 `python tools/capture_source.py --help`。重定位过的源文件用 `--source-debug-path` 指定原路径。只有 IR 的场合可省略 Python 文件。缺少可匹配调试信息时，优先找同版本缓存或用原配置导出；机器码改变后须使用与新构建相配的采集。
- **跨文件调用。** 上游源码在 Git 中时，采集器可同时传 `--source-repo <仓库> --source-revision <编译使用的完整commit>`。源码树已迁移时，用 `--source-debug-root` 指定 loc 中的原仓库路径。解析器从该 commit 读取只落在 helper 的行，查看器随指令切到对应文件。库外和缺证据的位置保留未映射。
- **已有归档。** 已导出的单阶段映射可传给 `collect_capture.py` 或 `import_capture.py` 的 `--source-map`，也可随选定 trace 目录保存为 `source-map.json` 自动加载。导入时核对 kernel、采集 ELF 的完整 SHA-256 和加载基址。旧版 `compilerDump.json` 或成对的 `pc-lines.json`、`triton-source.json` 仍可导入。新输出放在独立路径。
- **片上和 GM 数据。** 通用导入器保留显式访存操作数和编译导出的内存计划。对支持的设备，可由 CAModel 的源/目的模块、地址寄存器和 `process_bytes` 生成有界地址段。缺尺寸的 MMAD、FixPipe 或向量访问只提供读写提示。回放的中间字节数由时长和载荷推算。PC 累计开销来自匹配的 `visualize_data.bin`；原始 WAIT 事件包含 `RealStallCycles` 时才报告。
- **验收。** 在本机运行 `node "$SKILL_DIR/scripts/start-viewer.mjs" --capture "<批次目录>"` 并保持服务可用。逐阶段实点有映射的一条指令，记录子核、PC、IR 行、自动打开的 Python 文件与高亮行。对同一 DMA 对照写前、半程、写完及回拖时刻的槽位和字节。将 trace 总数、正时长数、源码覆盖和未知项与原数据核对；每核仿真跨度按最大结束减最小开始，Chrome trace 时间单位为 µs。真机等待比例对照同一 Block、子核的 CSV。向用户给出可直接打开的 URL、代表实例和证据路径。
