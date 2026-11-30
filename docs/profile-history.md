# 历史 A3 Profile

公开样本记录 2026-10-16 在 Ascend910_9382（A3）上运行的 H96 fixed 用例。采集配置为 batch 1、8192 tokens、96 heads、D128、chunk 64，使用 BF16 输入与 FP32 初末态，torch_npu / CANN Level0 记录了 12 次调用。采集时的 FlashKDA 源码见 [历史提交](https://github.com/Ascend/FlashKDA/commit/384c092c6bc2f1ee7c9b2be8073250326fa97738)。

公开样本保留首次调用窗口的 **49 条** kernel 区间、以该窗口首条事件为起点的毫秒数、原始行号及 Step 值。窗口在 Step 2 前结束，包含 Step 留空的 K2 区间。原始报告、CSV、绝对时戳、设备序号及机器信息留在本机。原始 CSV 和历史源码的 SHA-256 可用于本机复验。[公开时间线](../examples/profiles/kda-h96-20261016.json) · [历史校验清单](../sources/profile-provenance/kda-h96-20261016.json)

这是历史 A3 kernel 级采集。当前源码中的文件可能与当时版本不同，或已移动。样本元数据记录与当前快照的哈希对照。并发区间按并集计量。核内 C/V 重叠、张量位置和搬运字节超出采集粒度。

浏览器、默认检查、测试和构建直接使用公开样本。若持有原始 CSV，可对其校验 SHA-256 并重建脱敏样本，使用 `--output` 时可另存复验结果。

```powershell
node scripts/import-profile.mjs --preset kda-h96-20261016 --input <本机原始CSV路径>
```

若省略 `--input`，预设尝试从本机历史归档读取 CSV。设置 `KDA_HISTORY_PROFILE_CSV` 为本机 CSV 路径后，`npm test` 还会核对归档与公开样本的时间区间、统计和选取范围。普通 CSV 或 Chrome trace JSON 可在 Profile 页导入，也可用 `node scripts/import-profile.mjs --input <文件> --output <本机输出路径>` 导入。
