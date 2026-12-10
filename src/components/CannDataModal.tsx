import { importCapture, type CapturePackage } from '../data/importBundle';
import { Check, ChevronRight, Copy, Download, FileCode2, FileText, Layers, Upload, X } from 'lucide-react';
import { DiagnosticReportPanel } from './DiagnosticReportPanel';
import type { TrackDefinition } from '../types/pipeline';
import { useEffect, useMemo, useRef, useState } from 'react';
import { getCannDatasetPresets } from '../data/cannDatasets';
import { resolveHardwareProfile } from '../data/hardwareProfiles';
import type {
  CannArtifactBundle,
  CannDatasetProfileId,
  DataOrigin,
  DerivationAudit,
  ProvenanceRow,
} from '../types/cann';

interface CannDataModalProps {
  open: boolean;
  onClose: () => void;
  activeBundle: CannArtifactBundle;
  tracks: TrackDefinition[];
  capture?: CapturePackage;
  audit: DerivationAudit;
  provenance: ProvenanceRow[];
  foldMicroOps: boolean;
  onToggleFoldMicroOps: (next: boolean) => void;
  onSelectPreset: (profileId: Exclude<CannDatasetProfileId, 'custom'>) => void;
  onImportCustomBundle: (capture: CapturePackage) => void;
}

type ModalTab = 'pipeline' | 'raw' | 'import' | 'diagnosis';
type RawSection = 'trace' | 'memoryPlan' | 'pcMap' | 'pmu';

const ORIGIN_META: Record<DataOrigin, { label: string; tone: string }> = {
  measured: { label: 'CANN 实测采集', tone: 'text-emerald-700 dark:text-emerald-400' },
  compiler: { label: '编译期静态导出', tone: 'text-blue-700 dark:text-blue-400' },
  derived: { label: '前端引擎推算', tone: 'text-amber-700 dark:text-amber-400' },
  static_spec: { label: '芯片规格常量', tone: 'text-slate-600 dark:text-slate-400' },
  unavailable: { label: '当前源缺失 · 降级', tone: 'text-rose-600 dark:text-rose-400' },
};

export function CannDataModal({
  open,
  onClose,
  activeBundle,
  tracks,
  capture,
  audit,
  provenance,
  foldMicroOps,
  onToggleFoldMicroOps,
  onSelectPreset,
  onImportCustomBundle,
}: CannDataModalProps) {
  const [tab, setTab] = useState<ModalTab>('pipeline');
  const [examplesOpen, setExamplesOpen] = useState(false);
  const [rawSection, setRawSection] = useState<RawSection>('trace');
  const [importText, setImportText] = useState<string>('');
  const [importFile, setImportFile] = useState<File | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement;
    dialogRef.current?.focus();
    return () => { if (opener instanceof HTMLElement && opener.isConnected) opener.focus(); };
  }, [open]);

  const rawPreviewJson = useMemo(() => {
    if (rawSection === 'trace') {
      if (activeBundle.simTrace.length === 0) {
        return '// 当前为真机 msprof op (PMU 聚合) 模式，无逐指令 trace.json 报文';
      }
      return JSON.stringify(
        {
          tool: activeBundle.collectionMode === 'board_instr' ? 'msprof op InstrTimeline' : 'msprof op simulator (CAModel)',
          socVersion: activeBundle.socVersion,
          totalRecords: activeBundle.simTrace.length,
          previewFirst24: activeBundle.simTrace.slice(0, 24),
        },
        null,
        2
      );
    }
    if (rawSection === 'memoryPlan') {
      if (!activeBundle.compilerDump?.memoryPlan?.length) {
        return '// 当前数据集未包含编译器 PlanMemory 静态偏移表';
      }
      return JSON.stringify(
        {
          source: activeBundle.compilerDump.memorySource ?? 'BiShengIR PlanMemory',
          totalRegions: activeBundle.compilerDump.memoryPlan.length,
          memoryPlan: activeBundle.compilerDump.memoryPlan,
        },
        null,
        2
      );
    }
    if (rawSection === 'pcMap') {
      if (!activeBundle.compilerDump?.pcToIrMap?.length) {
        return '// 当前数据集未包含编译期 -g (DWARF PC -> IR) 符号映射表';
      }
      return JSON.stringify(
        {
          pass: activeBundle.compilerDump.kernelSource?.frontend === 'TileLang' ? 'PTO MLIR / ELF / TIR' : 'BiShengIR -g Debug Line Info',
          irFile: activeBundle.compilerDump.irFileName,
          pcToIrMap: activeBundle.compilerDump.pcToIrMap,
        },
        null,
        2
      );
    }
    if (!activeBundle.onChipPmu) {
      return '// 当前为仿真器模式，未挂载真机板端 PMU 聚合报表';
    }
    return JSON.stringify(activeBundle.onChipPmu, null, 2);
  }, [activeBundle, rawSection]);

  if (!open) return null;

  const handleLoadTemplateToEditor = () => {
    setImportFile(null);
    const compactSample: CannArtifactBundle = {
      ...activeBundle,
      id: 'custom',
      label: `${activeBundle.label} (自定义副本)`,
      shortLabel: '自定义导入',
      simTrace: activeBundle.simTrace.slice(0, 80),
    };
    setImportText(JSON.stringify(compactSample, null, 2));
    setImportError(null);
  };

  const handleDownloadBundle = () => {
    const original = capture?.stages[0].profile ?? activeBundle;
    const isPackage = capture && (capture.stages.length > 1 ||
      capture.label !== original.label || capture.stages[0].id !== original.kernelName);
    const data = isPackage ? capture : original;
    const blob = new Blob([JSON.stringify(data)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = data === capture ? `${capture.label}.json` : `cann_${activeBundle.id}_${activeBundle.kernelName}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyPreview = async () => {
    try {
      await navigator.clipboard.writeText(rawPreviewJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable in restricted sandbox
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setImportFile(file);
    setImportText('');
    setImportError(null);
    e.target.value = '';
  };

  const handleApplyImport = async () => {
    setImportError(null);
    if (!importFile && !importText.trim()) {
      setImportError('请先粘贴或上传 CANN JSON 数据包，或点击“载入当前模板”进行编辑。');
      return;
    }
    try {
      const text = importFile ? await importFile.text() : importText;
      const normalized = importCapture(JSON.parse(text.trim()), activeBundle.socVersion);
      onImportCustomBundle(normalized);
      onClose();
    } catch (err) {
      setImportError(`JSON 解析失败：${err instanceof Error ? err.message : '格式无效'}`);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[2px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        ref={dialogRef} role="dialog" aria-modal="true" aria-label="数据与溯源" tabIndex={-1}
        onKeyDown={e => {
          e.stopPropagation();
          if (e.key === 'Escape') onClose();
          if (e.key === 'Tab') {
            const controls = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(
              'button:enabled, input:enabled, select:enabled, textarea:enabled, a[href], [tabindex="0"]'
            )).filter(el => el.getClientRects().length);
            const first = controls[0], last = controls.at(-1);
            if (e.shiftKey && (document.activeElement === first || document.activeElement === e.currentTarget)) {
              e.preventDefault();
              last?.focus();
            } else if (!e.shiftKey && document.activeElement === last) {
              e.preventDefault();
              first?.focus();
            }
          }
        }}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-[960px] max-h-[86vh] flex flex-col rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 shadow-2xl overflow-hidden text-slate-800 dark:text-slate-100"
      >
        {/* Header */}
        <div className="px-5 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center gap-2 shrink-0">
          <h2 className="mr-auto min-w-0 text-[15px] font-semibold text-slate-900 dark:text-white">
            CANN 原始数据接入与推算引擎
          </h2>
          <input ref={fileInputRef} type="file" accept=".json,application/json" onChange={handleFileUpload} hidden />
          <button type="button" title="导入自定义 JSON" aria-label="导入自定义 JSON"
            aria-pressed={tab === 'import'} onClick={() => {
              setTab('import');
              fileInputRef.current?.click();
            }}
            className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-slate-600 hover:bg-slate-100 aria-pressed:bg-blue-50 aria-pressed:text-blue-600 dark:text-slate-300 dark:hover:bg-slate-800 dark:aria-pressed:bg-blue-950 dark:aria-pressed:text-blue-400">
            <Upload size={15} /><span className="hidden sm:inline">导入 JSON</span>
          </button>
          <button type="button" title="导出当前 JSON" aria-label="导出当前 JSON" onClick={handleDownloadBundle}
            className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800">
            <Download size={15} /><span className="hidden sm:inline">导出 JSON</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭窗口"
            className="w-8 h-8 rounded-md flex items-center justify-center text-slate-400 hover:text-slate-800 dark:hover:text-slate-100 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div className="px-5 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900 flex items-center justify-between gap-4 shrink-0">
          <div className="flex items-center gap-3 sm:gap-6 overflow-x-auto text-xs font-medium">
            {(
              [
                ['pipeline', '采集场景与推算链路', Layers],
                ['raw', '原始 CANN 报文预览', FileCode2],
                ['diagnosis', '诊断报告', FileText],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`py-2.5 border-b-2 flex items-center gap-1.5 transition cursor-pointer whitespace-nowrap ${
                  tab === id
                    ? 'border-blue-600 text-blue-600 dark:text-blue-400 font-semibold'
                    : 'border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 min-h-0">
          {tab === 'diagnosis' && <DiagnosticReportPanel bundle={activeBundle} capture={capture} tracks={tracks} />}
          {tab === 'pipeline' && (
            <>
              {/* 3 Realistic CANN Scenarios */}
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button type="button" aria-expanded={examplesOpen} aria-controls="cann-capture-examples"
                    onClick={() => setExamplesOpen(open => !open)}
                    className="inline-flex items-center gap-1.5 py-1 text-xs font-semibold text-slate-700 hover:text-blue-600 dark:text-slate-200 dark:hover:text-blue-400">
                    <ChevronRight size={15} className={examplesOpen ? 'rotate-90' : ''} />
                    数据采集示例example
                  </button>
                  {audit.capabilities.hasCycleTimeline && audit.capabilities.hasIrMapping && (
                    <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={foldMicroOps}
                        onChange={(e) => onToggleFoldMicroOps(e.target.checked)}
                        className="w-3.5 h-3.5 rounded accent-blue-600 cursor-pointer"
                      />
                      <span>按 (IR 行号, 迭代) 折叠同源微指令</span>
                    </label>
                  )}
                </div>

                <div id="cann-capture-examples" hidden={!examplesOpen}>
                  <div className="mt-2.5 grid grid-cols-1 md:grid-cols-3 gap-3">
                  {(Object.values(
                    getCannDatasetPresets(resolveHardwareProfile(activeBundle.socVersion).id)
                  ) as CannArtifactBundle[]).map((preset) => {
                    const isActive = activeBundle.id === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() =>
                          onSelectPreset(preset.id as Exclude<CannDatasetProfileId, 'custom'>)
                        }
                        className={`text-left p-3.5 rounded-lg border transition cursor-pointer flex flex-col justify-between gap-2 ${
                          isActive
                            ? 'border-blue-600 bg-blue-50/50 dark:bg-blue-950/30'
                            : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:border-slate-300 dark:hover:border-slate-700'
                        }`}
                      >
                        <div>
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-900 dark:text-white">
                              {preset.shortLabel}
                            </span>
                            {isActive && (
                              <span className="text-[11px] font-medium text-blue-600 dark:text-blue-400">
                                当前生效
                              </span>
                            )}
                          </div>
                          <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1.5 leading-relaxed">
                            {preset.description}
                          </p>
                        </div>
                        <div className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 pt-2 border-t border-slate-100 dark:border-slate-800 tabular-nums">
                          Trace {preset.simTrace.length} 条 ·{' '}
                          {preset.compilerDump ? '含 IR/PlanMemory' : '无编译符号'}
                          {preset.onChipPmu ? ' · 含板端 PMU' : ''}
                        </div>
                      </button>
                    );
                  })}
                  </div>
                </div>
              </div>

              {/* Live Engine Reconstruction Summary Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 py-3 px-4 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 font-mono tabular-nums">
                <div>
                  <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                    原始微指令输入
                  </div>
                  <div className="text-lg font-semibold text-slate-900 dark:text-white mt-0.5">
                    {audit.rawMicroOpCount}
                    <span className="text-[11px] font-normal text-slate-400 ml-1">ops</span>
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                    重建时间线事件
                  </div>
                  <div className="text-lg font-semibold text-blue-600 dark:text-blue-400 mt-0.5">
                    {audit.foldedEventCount}
                    <span className="text-[11px] font-normal text-slate-400 ml-1">
                      ({audit.microOpFoldingRatio}× 折叠)
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                    FIFO 配对同步边
                  </div>
                  <div className="text-lg font-semibold text-slate-900 dark:text-white mt-0.5">
                    {audit.pairedIntraCoreEdges + audit.pairedCrossCoreEdges}
                    <span className="text-[11px] font-normal text-slate-400 ml-1">
                      (跨核 {audit.pairedCrossCoreEdges})
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                    推算停顿归因
                  </div>
                  <div className="text-lg font-semibold text-amber-600 dark:text-amber-400 mt-0.5">
                    {audit.attributedWaitStalls + audit.attributedBandwidthStalls}
                    <span className="text-[11px] font-normal text-slate-400 ml-1">
                      (拥塞 {audit.attributedBandwidthStalls})
                    </span>
                  </div>
                </div>
                <div>
                  <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                    Spill 属性标记
                  </div>
                  <div className="text-lg font-semibold text-slate-900 dark:text-white mt-0.5">
                    {audit.taggedSpills}
                    <span className="text-[11px] font-normal text-slate-400 ml-1">对</span>
                  </div>
                </div>
              </div>

              {/* Field-by-Field Provenance Audit Table */}
              <div>
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-200 mb-2">
                  字段来源与推算规则对照表
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 overflow-hidden">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="bg-slate-50 dark:bg-slate-800/70 text-[11px] text-slate-500 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                      <tr>
                        <th className="py-2 px-3 font-medium">视图数据 / 字段</th>
                        <th className="py-2 px-3 font-medium w-[136px]">数据性质</th>
                        <th className="py-2 px-3 font-medium">原始来源</th>
                        <th className="py-2 px-3 font-medium">推算 / 映射方式</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-[11.5px]">
                      {provenance.map((row) => {
                        const meta = ORIGIN_META[row.origin];
                        return (
                          <tr key={row.field} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                            <td className="py-2 px-3 font-medium text-slate-800 dark:text-slate-100">
                              {row.field}
                            </td>
                            <td className={`py-2 px-3 font-semibold whitespace-nowrap ${meta.tone}`}>
                              {meta.label}
                            </td>
                            <td className="py-2 px-3 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                              {row.source}
                            </td>
                            <td className="py-2 px-3 text-slate-500 dark:text-slate-400">
                              {row.method}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {tab === 'raw' && (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div className="flex items-center gap-1 p-1 rounded-md bg-slate-100 dark:bg-slate-800 text-xs">
                  {(
                    [
                      ['trace', `trace.json (${activeBundle.simTrace.length})`],
                      ['memoryPlan', `PlanMemory (${activeBundle.compilerDump?.memoryPlan?.length ?? 0})`],
                      ['pcMap', `PC→IR (${activeBundle.compilerDump?.pcToIrMap?.length ?? 0})`],
                      ['pmu', `真机 PMU (${activeBundle.onChipPmu ? '已挂载' : '无'})`],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setRawSection(id)}
                      className={`px-2.5 py-1 rounded text-[11.5px] font-medium transition cursor-pointer whitespace-nowrap ${
                        rawSection === id
                          ? 'bg-white dark:bg-slate-700 text-slate-900 dark:text-white shadow-2xs'
                          : 'text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={handleCopyPreview}
                  className="px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 flex items-center gap-1.5 transition cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? '已复制' : '复制报文'}</span>
                </button>
              </div>

              <pre className="p-3.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 font-mono text-[11px] leading-relaxed text-slate-700 dark:text-slate-300 overflow-auto max-h-[420px]">
                {rawPreviewJson}
              </pre>
            </div>
          )}

          {tab === 'import' && (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  上传或粘贴算子的 JSON 数据包。包含多个函数时，可在顶部选择要查看的函数。
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleLoadTemplateToEditor}
                    className="px-3 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-700 cursor-pointer"
                  >
                    载入当前样本到编辑器
                  </button>
                </div>
              </div>

              {importFile ? (
                <div className="flex items-center gap-3 text-xs">
                  <span>{importFile.name} · {(importFile.size / 1024 / 1024).toFixed(2)} MiB</span>
                  <button type="button" className="text-blue-600" onClick={async () => {
                    try {
                      setImportText(await importFile.text());
                      setImportFile(null);
                    } catch { setImportError('读取文件失败。'); }
                  }}>编辑 JSON</button>
                </div>
              ) : <textarea
                value={importText}
                onChange={(e) => setImportText(e.target.value)}
                spellCheck={false}
                placeholder='{"kernelName": "my_op", "socVersion": "Ascend950", "freqGHz": 1.8, "simTrace": [...], "compilerDump": {...}}'
                className="w-full h-[320px] p-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 font-mono text-[11px] text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-blue-500/30 resize-none"
              />}

              {importError && (
                <div className="px-3 py-2 rounded-md border border-rose-200 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 text-xs text-rose-700 dark:text-rose-300">
                  {importError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-4 py-2 rounded-md border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={handleApplyImport}
                  className="px-4 py-2 rounded-md bg-blue-600 hover:bg-blue-700 text-xs font-semibold text-white transition cursor-pointer"
                >
                  执行推算并渲染
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
