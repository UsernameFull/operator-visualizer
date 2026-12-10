import { resolveHardwareProfile } from '../data/hardwareProfiles';
import type { CannArtifactBundle, CannSimTraceRecord } from '../types/cann';
import type { TrackDefinition } from '../types/pipeline';
import { formatHeatPercent } from './WindowHeatmapAnalyzer';

interface Finding {
  title: string;
  evidence: string;
  action: string;
  verify: string;
}

export interface StageDiagnosis {
  stage: string;
  kernel: string;
  soc: string;
  observations: string[];
  findings: Finding[];
}

export const diagnosisCriteria = '按各函数的完整采集记录分析。等待占比达到 10%、Bank 或 Bank Group 冲突达到 5%、单条流水活跃率独居首位且达到 50% 时列出排查建议。收益需用相同输入复测。';

const valid = (v: unknown, max = Infinity): v is number =>
  typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= max;

function instructionLocation(bundle: CannArtifactBundle, rec: CannSimTraceRecord): string {
  const parts = [rec.coreId, rec.mnemonic, `PC ${rec.pc}`];
  const dump = bundle.compilerDump;
  const row = dump?.pcToIrMap.find(b => b.coreId === rec.coreId && b.pc.toLowerCase() === rec.pc.toLowerCase());
  if (dump && row && row.irLine > 0 && row.irLine <= dump.irTextLines.length) {
    parts.push(`${dump.irFileName || 'IR'} 第 ${row.irLine} 行`);
    const source = dump.kernelSource ?? dump.tritonSource;
    const file = source && [source, ...(source.relatedFiles ?? [])].find(f => f.irToSource[row.irLine]);
    if (file) parts.push(`${file.fileName} 第 ${file.irToSource[row.irLine]} 行`);
  }
  return parts.join(' · ');
}

function inspectTrace(bundle: CannArtifactBundle, report: StageDiagnosis) {
  const records = bundle.simTrace;
  let points = 0, start = Infinity, end = -Infinity;
  let longest: CannSimTraceRecord | undefined, wait: CannSimTraceRecord | undefined;
  const duration = (r: CannSimTraceRecord) => r.endCycle - r.startCycle;
  for (const rec of records) {
    if (rec.timestampOnly) { points++; continue; }
    start = Math.min(start, rec.startCycle);
    end = Math.max(end, rec.endCycle);
    if (duration(rec) <= 0) continue;
    if (!longest || duration(rec) > duration(longest)) longest = rec;
    if ((rec.syncOp?.kind === 'wait_flag' || rec.syncOp?.kind === 'sync_block_wait') &&
        (!wait || duration(rec) > duration(wait))) wait = rec;
  }
  const traceName = bundle.collectionMode === 'board_instr' ? '真机 InstrTimeline' : 'CAModel';
  if (bundle.captureSource?.dataLoss) report.observations.push('InstrTimeline 报告通道丢数，统计范围为已记录的指令。');
  if (!records.length) { report.observations.push('CAModel 逐指令数据未采集。'); return; }
  report.observations.push(`${traceName} 共 ${records.length} 条原始指令记录，其中 ${records.length - points} 条有起止周期，${points} 条仅有时间点。`);
  if (end >= start) report.observations.push(`已采集指令区间覆盖 ${start}–${end} cyc，跨度 ${end - start} cyc。`);
  if (longest) report.observations.push(`最长单条指令区间为 ${duration(longest)} cyc（${longest.startCycle}–${longest.endCycle} cyc）。${instructionLocation(bundle, longest)}。`);
  if (wait) {
    report.findings.push({
      title: '检查耗时最长的同步等待',
      evidence: `${traceName} · ${instructionLocation(bundle, wait)}，${wait.startCycle}–${wait.endCycle} cyc，WAIT 指令耗时 ${duration(wait)} cyc。硬件停顿计数 ${valid(wait.realStallCycles) ? wait.realStallCycles + ' cyc' : '未采集'}。`,
      action: '在该周期查看 WAIT 对应的生产者。若生产者启动较晚，尝试提前发起搬运，或把无依赖的计算移入等待区间。',
      verify: '固定输入及核配置，比较同一 PC 的 WAIT 区间和板端总周期，并核对输出数值。',
    });
  } else if (longest && !report.findings.length) {
    report.findings.push({
      title: '核对最长指令对执行时间的影响',
      evidence: `${traceName} · ${instructionLocation(bundle, longest)} 的单次区间为 ${duration(longest)} cyc。`,
      action: '在泳道查看下游首次使用结果的时刻。若该指令阻塞消费者，尝试把独立工作提前，与它重叠执行。',
      verify: '比较同一输入的消费者启动周期和板端运行时长。',
    });
  }
}

export function diagnoseStage(stage: string, bundle: CannArtifactBundle, tracks: readonly TrackDefinition[]): StageDiagnosis {
  const report: StageDiagnosis = {stage, kernel: bundle.kernelName, soc: bundle.socVersion, observations: [], findings: []};
  if (bundle.id !== 'custom') report.observations.push('数据来源为查看器内置演示场景。');
  const pmu = bundle.onChipPmu;
  if (pmu) {
    const block = pmu.blockId ?? bundle.compilerDump?.memorySource?.blockId;
    const scope = block == null ? 'PMU 汇总（Block 未标明）' : `PMU · Block ${block}`;
    const sample = valid(pmu.totalCycles) ? `${pmu.totalCycles} cyc` : '未采集';
    report.observations.push(`${scope} · 板端总周期 ${sample}，L2 命中率 ${formatHeatPercent(valid(pmu.l2CacheHitRatePct, 100) ? pmu.l2CacheHitRatePct : null)}。`);
    if (valid(pmu.gmReadGBs) || valid(pmu.gmWriteGBs)) {
      const rate = (value?: number) => valid(value) ? `${Number(value.toFixed(2))} GB/s` : '未采集';
      const source = pmu.gmBandwidthSource === 'derived_bytes_per_block_cycle' ? '按 Block 字节数和周期换算' : '采集包汇总';
      report.observations.push(`${scope} · GM 读 ${rate(pmu.gmReadGBs)}，写 ${rate(pmu.gmWriteGBs)}（${source}）。`);
    }
    const peaks = Object.entries(pmu.peakBufferKiB ?? {}).filter(([, v]) => valid(v));
    if (peaks.length) report.observations.push(`${scope} · 片上占用峰值为 ${peaks.map(([mem, kib]) => `${mem} ${kib} KiB`).join('、')}。`);
    const hardware = resolveHardwareProfile(bundle.socVersion);
    const counters = (pmu.pipeMetrics ?? []).filter(m => tracks[m.trackIdx] && (hardware.hasSimdRf || tracks[m.trackIdx].pipe !== 'RF'));
    const label = (idx: number) => `${tracks[idx].group} ${tracks[idx].pipe}`;
    const busy = counters.filter(m => valid(m.activePct, 100)).sort((a, b) => b.activePct! - a.activePct!);
    if (busy.length) {
      const top = busy[0].activePct!;
      const names = busy.filter(m => m.activePct === top).map(m => label(m.trackIdx)).join('、');
      report.observations.push(`${scope} · ${busy.length} 条有计数的流水中，最高活跃率为 ${formatHeatPercent(top)}（${names}）。`);
    }
    // Older captures keep wait ratios only in ResourceConflictRatio.csv.
    const waits = counters.filter(m => valid(m.waitPct, 100)).map(m => ({name: label(m.trackIdx), pct: m.waitPct!}));
    const conflicts = block == null ? undefined : pmu.resourceConflict?.[block];
    for (const [core, row] of Object.entries(conflicts ?? {})) {
      for (const [metric, ratio] of Object.entries(row)) {
        if (metric.endsWith('_wait_ratio') && valid(ratio, 1)) waits.push({name: `${core} · ${metric}`, pct: ratio * 100});
      }
    }
    const wait = waits.sort((a, b) => b.pct - a.pct)[0];
    if (wait) {
      const evidence = `${scope} · ${wait.name} 的等待占比为 ${formatHeatPercent(wait.pct)}。`;
      report.observations.push(evidence);
      if (wait.pct >= 10) report.findings.push({
        title: '检查流水等待的来源', evidence,
        action: '沿该流水的同步线和读写依赖找到前序指令。若等待来自输入供给，尝试提前加载下一个 tile。',
        verify: '固定输入与 Block，对比该流水的等待占比及板端总周期。',
      });
    }
    for (const [core, row] of Object.entries(conflicts ?? {})) {
      const bank = row.aiv_vec_bank_cflt_ratio, group = row.aiv_vec_bankgroup_cflt_ratio;
      const pct = Math.max(valid(bank, 1) ? bank * 100 : 0, valid(group, 1) ? group * 100 : 0);
      if (pct >= 5) report.findings.push({
        title: `检查 ${core} 的 UB 访问布局`,
        evidence: `${scope} · ${core} 的 Bank 冲突为 ${formatHeatPercent(valid(bank, 1) ? bank * 100 : null)}，Bank Group 冲突为 ${formatHeatPercent(valid(group, 1) ? group * 100 : null)}。`,
        action: '检查 Vector 同时读取的 UB 操作数及其步幅，尝试调整其中一个张量的行间距或分块布局。',
        verify: '在同一 Block 复测两个冲突计数和总周期，并检查额外 padding 的 UB 占用。',
      });
    }
    if (busy.length && busy[0].activePct! >= 50 && busy.filter(m => m.activePct === busy[0].activePct).length === 1) {
      const top = busy[0], pipe = tracks[top.trackIdx].pipe;
      const action = pipe === 'Scalar' ? '查看循环控制、地址计算和标量配置指令。若循环内重复计算不变量，尝试移到循环外。'
        : pipe.startsWith('MTE') ? '核对该搬运流水的连续访问和 tile 复用，尝试合并相邻小搬运或复用已加载的数据。'
        : '检查该流水的输入形状、重复计算与尾块，选择一个热点尝试调整分块。';
      report.findings.push({title: `优先分析 ${label(top.trackIdx)}`, evidence: `${scope} · 该流水活跃率为 ${formatHeatPercent(top.activePct)}，在已采流水中最高。`,
        action, verify: '保持输入、预热与启动配置一致，对比该流水活跃率、板端总周期和数值误差。'});
    }
  } else report.observations.push('板端 PMU 未采集。');
  inspectTrace(bundle, report);
  if (!report.findings.length && !bundle.simTrace.some(r => !r.timestampOnly) && (!pmu || !pmu.pipeMetrics?.length)) report.findings.push({
    title: '补充可验证的性能基线',
    evidence: '当前数据未提供可定位的正时长热点，已有计数也未触发等待、冲突或流水活跃率排查条件。',
    action: '在相同输入上采集带 ts 和 dur 的 CAModel 指令区间及对应 Block 的板端 PMU，保留同构建的源码映射。',
    verify: '确认可以从泳道读取单次耗时，并在 PMU 中对照同一 Block 的等待和活跃率。',
  });
  if (!report.findings.length) report.observations.push('已有指标未触发优化排查条件。');
  return report;
}

function markdownText(value: string): string {
  return value.replace(/[\r\n]+/g, ' ').replace(/([\\`*_{}\[\]<>#!|~])/g, '\\$1');
}

export function diagnosticMarkdown(title: string, stages: StageDiagnosis[]): string {
  const lines = [`# ${markdownText(title)} · 诊断报告`, '', diagnosisCriteria, ''];
  for (const r of stages) {
    lines.push(`## ${markdownText(r.stage)}`, '', `Kernel ${markdownText(r.kernel)} · ${markdownText(r.soc)}`, '',
      '### 采集结果', '', ...r.observations.map(s => '- ' + markdownText(s)), '', '### 优化建议', '');
    if (!r.findings.length) lines.push('暂无针对性的优化建议。', '');
    for (const f of r.findings) lines.push(`#### ${markdownText(f.title)}`, '', markdownText(f.evidence), '',
      `- ${markdownText(f.action)}`, `- 复测时，${markdownText(f.verify)}`, '');
  }
  return lines.join('\n');
}
