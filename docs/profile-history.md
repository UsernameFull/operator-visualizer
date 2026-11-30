# 历史 A3 Profile

公开样本记录 2026-10-16 在 Ascend910_9382（A3）上运行的 H96 fixed 用例。采集配置为 batch 1、8192 tokens、96 heads、D128、chunk 64，使用 BF16 输入与 FP32 初末态，torch_npu / CANN Level0 记录了 12 次调用。采集记录中的 FlashKDA 提交为 `384c092c6bc2f1ee7c9b2be8073250326fa97738`。[公开提交](https://github.com/Ascend/FlashKDA/commit/384c092c6bc2f1ee7c9b2be8073250326fa97738)

公开样本保留首次调用窗口的 **49 条** kernel 区间、以该窗口首条事件为起点的毫秒数、原始行号及 Step 值。窗口在 Step 2 前结束，包含 Step 留空的 K2 区间。原始报告、CSV、绝对时戳、设备序号及机器信息留在本机。原始 CSV 和历史源码的 SHA-256 可用于本机复验。[公开时间线](../examples/profiles/kda-h96-20261016.json) · [历史校验清单](../sources/profile-provenance/kda-h96-20261016.json)

历史清单中的 7 个源码哈希记录采集工作树中的实际文件字节。与上述公开提交的对应文件逐项比对时，4 个文件字节一致，`flash_kda_npu/README.md` 和 `flash_kda_npu/tests/test_fwd.py` 转为 CRLF 后匹配。`flash_kda_npu/benchmarks/bench_fwd.py` 的公开版本无法复现采集哈希，已核对 LF、CRLF、UTF-8 BOM 和末尾换行的组合。清单同时记录公开 benchmark 文件的 SHA-256。[历史校验清单](../sources/profile-provenance/kda-h96-20261016.json) · [公开 benchmark 文件](https://github.com/Ascend/FlashKDA/blob/384c092c6bc2f1ee7c9b2be8073250326fa97738/flash_kda_npu/benchmarks/bench_fwd.py)

样本元数据另行记录采集哈希与应用当前快照的对比。49 条历史 A3 区间由原始 CSV 验证，归属采集时的 H96 fixed 用例。并发区间按并集计量。核内 C/V 重叠、张量位置和搬运字节超出采集粒度。

浏览器、默认检查、测试和构建直接使用公开样本。若持有原始 CSV，可对其校验 SHA-256 并重建脱敏样本，使用 `--output` 时可另存复验结果。

```powershell
node scripts/import-profile.mjs --preset kda-h96-20261016 --input <本机原始CSV路径>
```

若省略 `--input`，预设尝试从本机历史归档读取 CSV。设置 `KDA_HISTORY_PROFILE_CSV` 为本机 CSV 路径后，`npm test` 还会核对归档与公开样本的时间区间、统计和选取范围。普通 CSV 或 Chrome trace JSON 可在 Profile 页导入，也可用 `node scripts/import-profile.mjs --input <文件> --output <本机输出路径>` 导入。
