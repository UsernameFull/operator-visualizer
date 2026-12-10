import { accessLabel } from '../engine/AddressMemory';
import { useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react';
import { ubOperandBytes } from '../engine/UbTensorPlan';
import { PIPE_COLORS, streamColor } from '../data/chipGeometry';
import type { CannOnChipPmuSummary, DataOrigin, DerivationAudit, InstructionProfile, ProvenanceRow, TritonSource } from '../types/cann';
import { ResourceConflictPanel } from './ResourceConflictPanel';
import { highlightPython } from './highlightPython';
import { IrListing, type LiveIrLineInfo } from './IrListing';
import { SourceCode, SourceViewerTools } from './SourceViewerTools';
import type { TimeDisplay } from '../engine/TimeDisplay';
import type {
  BufferFilterGroup,
  BufferLiveState,
  BufferRegionDef,
  IRLine,
  MemoryDependency,
  PipelineEvent,
  RightDrawerTab,
  SyncEdge,
  TimelineDependency,
  TrackDefinition,
} from '../types/pipeline';

const HAZARD_LABELS = { RAW: '写后读', WAR: '读后写', WAW: '写后写' } as const;

const ORIGIN_LABEL: Record<DataOrigin, { text: string; cls: string }> = {
  measured: { text: '实测', cls: 'text-emerald-600 dark:text-emerald-400' },
  compiler: { text: '编译', cls: 'text-blue-600 dark:text-blue-400' },
  derived: { text: '推算', cls: 'text-amber-600 dark:text-amber-400' },
  static_spec: { text: '常量', cls: 'text-slate-500 dark:text-slate-400' },
  unavailable: { text: '缺失', cls: 'text-rose-600 dark:text-rose-400' },
};

interface RightInspectorDrawerProps {
  pmu?: CannOnChipPmuSummary;
  instructionProfile?: InstructionProfile;
  memoryEdges: MemoryDependency[];
  width?: number;
  activeTab: RightDrawerTab;
  onTabChange: (tab: RightDrawerTab) => void;
  selectedEvent: PipelineEvent | null;
  selectedTrack: TrackDefinition | null;
  gmInstruction?: string;
  selectedDependency: TimelineDependency | null;
  upstreamEdges: SyncEdge[];
  downstreamEdges: SyncEdge[];
  getEventById: (id: number) => PipelineEvent | undefined;
  onSelectEvent: (ev: PipelineEvent) => void;
  timeDisplay: TimeDisplay;
  irLines: IRLine[];
  events: PipelineEvent[];
  codeKind?: 'assembly' | 'mlir';
  tritonSource?: TritonSource;
  mappedIrLines: ReadonlySet<number>;
  irFileName: string;
  activeIrLine: number | null;
  liveIrLines: Record<number, LiveIrLineInfo>;
  isPlaying: boolean;
  onClickIrLine: (lineNo: number, toggle?: boolean) => PipelineEvent | null | undefined;
  irScrollRef: MutableRefObject<HTMLDivElement | null>;
  bufFilter: BufferFilterGroup;
  onBufFilterChange: (filter: BufferFilterGroup) => void;
  bufferRegions: readonly BufferRegionDef[];
  bufStates: Map<string, BufferLiveState>;
  selectedBufId: string | null;
  onClickBufferRow: (bufId: string, activeEv: PipelineEvent | null) => void;
  audit: DerivationAudit;
  provenance: ProvenanceRow[];
  onOpenDataModal: () => void;
}

export function RightInspectorDrawer({
  pmu,
  instructionProfile,
  memoryEdges,
  width,
  activeTab,
  onTabChange,
  selectedEvent,
  selectedTrack,
  gmInstruction,
  selectedDependency,
  upstreamEdges,
  downstreamEdges,
  getEventById,
  onSelectEvent,
  timeDisplay,
  irLines,
  events,
  codeKind,
  tritonSource: entrySource,
  mappedIrLines,
  irFileName,
  activeIrLine,
  liveIrLines,
  onClickIrLine,
  irScrollRef,
  bufFilter,
  onBufFilterChange,
  bufferRegions,
  bufStates,
  selectedBufId,
  onClickBufferRow,
  audit,
  provenance,
  onOpenDataModal,
}: RightInspectorDrawerProps) {
  const { format: fmtTime, unit: unitLabel } = timeDisplay;
  const hasTiming = audit.capabilities.hasCycleTimeline;
  const captureTime = (cycles: number) => unitLabel === 'µs' ? `${fmtTime(cycles)} µs` : `${cycles} cyc`;
  const pcSample = selectedEvent?.pc && selectedTrack && (selectedEvent.microOpCount ?? 1) === 1
    ? instructionProfile?.byCore?.[selectedTrack.group]?.[selectedEvent.pc.toLowerCase()] : undefined;
  const isMemoryDependency = selectedDependency && 'reasons' in selectedDependency;
  const liveLineCount = Object.keys(liveIrLines).length;
  const { hasIrMapping, hasStaticMemoryPlan } = audit.capabilities;
  const [sourceOverride, setSourceOverride] = useState<{ event: PipelineEvent | null; view: 'ir' | 'triton' }>();
  const [detailPercent, setDetailPercent] = useState(54);
  const dragOffset = useRef(0);
  const splitContainer = useRef<HTMLDivElement>(null);
  const resizeDetails = (percent: number) => setDetailPercent(Math.max(15, Math.min(85, percent)));
  const sourceFiles = useMemo(() => entrySource ? [entrySource, ...(entrySource.relatedFiles ?? [])] : [], [entrySource]);
  const tritonSource = sourceFiles.find(file => activeIrLine && file.irToSource[activeIrLine]) ?? entrySource;
  const sourceLabel = entrySource?.frontend ?? 'Triton';
  const compiledLabel = codeKind === 'mlir' ? 'MLIR' : codeKind === 'assembly' ? '汇编' : 'IR';
  const sourceView = sourceOverride?.event === selectedEvent ? sourceOverride.view
    : selectedEvent?.irLine && sourceFiles.some(file => file.irToSource[selectedEvent.irLine]) ? 'triton' : 'ir';
  const showTriton = sourceView === 'triton' && !!tritonSource?.lines.length;
  const pythonRows = useMemo(() => showTriton ? highlightPython(tritonSource.lines) : [], [showTriton, tritonSource]);
  const irText = useMemo(() => irLines.map(row => row.tokens.map(token => token.text).join('')), [irLines]);
  const linkedIrLines = useMemo(() => {
    const lines = new Set(mappedIrLines);
    for (const file of sourceFiles) for (const line of Object.keys(file.irToSource)) lines.add(Number(line));
    return lines;
  }, [mappedIrLines, sourceFiles]);
  const sourceRow = useRef<HTMLDivElement>(null);
  const selectSourceLine = (line: number) => {
    const event = onClickIrLine(line, false);
    if (event !== undefined) setSourceOverride({event, view: 'triton'});
  };
  const sourceLine = activeIrLine ? tritonSource?.irToSource[activeIrLine] : undefined;
  const callsiteFrames = activeIrLine ? tritonSource?.irToCallsite?.[activeIrLine] : undefined;
  const irBySource = useMemo(() => {
    const rows = new Map<number, number[]>();
    for (const [ir, line] of Object.entries(tritonSource?.irToSource ?? {})) {
      if (!rows.has(line)) rows.set(line, []);
      rows.get(line)!.push(Number(ir));
    }
    return rows;
  }, [tritonSource]);
  const sourceEvents = useMemo(() => {
    if (!showTriton || !sourceLine) return [];
    return events.filter(ev => tritonSource.irToSource[ev.irLine] === sourceLine);
  }, [events, showTriton, sourceLine, tritonSource]);
  useEffect(() => {
    if (activeTab !== 'ir') return;
    const row = showTriton ? sourceRow.current : activeIrLine && irScrollRef.current?.querySelector(`[data-ir-line="${activeIrLine}"]`);
    if (row && !row.closest('[data-source-searching]')) row.scrollIntoView({block: 'nearest', inline: 'nearest'});
  }, [activeTab, showTriton, activeIrLine, selectedEvent, irScrollRef, tritonSource]);

  const targetBufInfo = selectedEvent?.dstBuf
    ? bufferRegions.find((b) => b.id === selectedEvent.dstBuf)
    : null;

  const filteredBuffers = Array.from(bufStates.values(), st => st.buf).filter((b) => {
    if (b.group === 'gm') return false;
    const st = bufStates.get(b.id);
    const isAct = Boolean(st && (st.status === 'writing' || st.activeReaders > 0));
    if (bufFilter === 'active') return isAct;
    if (bufFilter === 'aic') return b.group === 'aic';
    if (bufFilter === 'aiv0') return b.group === 'aiv0';
    if (bufFilter === 'aiv1') return b.group === 'aiv1';
    return true;
  });

  return (
    <aside
      style={{ width: width ?? 'clamp(240px, 26.8%, 55vw)' }}
      className="shrink-0 bg-white dark:bg-slate-900 flex flex-col min-h-0 z-10"
    >
      {/* 3-Tab Header */}
      <div className="h-[36px] shrink-0 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/80 flex items-stretch text-[11.5px] font-medium">
        {(
          [
            ['ir', '指令 & IR'],
            ['buf', '片上缓存'],
            ['pmu', 'PMU'],
            ['provenance', '数据溯源'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => onTabChange(id)}
            className={`flex-1 border-b-2 transition cursor-pointer whitespace-nowrap ${
              activeTab === id
                ? 'border-blue-600 text-blue-600 dark:text-blue-400 font-semibold bg-white dark:bg-slate-900'
                : 'border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {activeTab === 'pmu' && <ResourceConflictPanel pmu={pmu} />}

      {/* TAB 1: Instruction Metadata (Raw vs Derived) + HIVM/PTO IR */}
      <div ref={splitContainer} className={`${activeTab === 'ir' ? 'flex' : 'hidden'} flex-1 flex-col min-h-0 overflow-hidden`}>
        <div id="inspector-instruction-details" style={{height: `${detailPercent}%`}} className="p-3 shrink-0 overflow-y-auto">
          {!selectedEvent ? (
            <div className="text-xs text-slate-400 dark:text-slate-500 py-5 text-center leading-relaxed">
              点击时间线任意指令块
              <br />
              查看 CANN 原始采集字段、引擎推算归因与 IR 联动
            </div>
          ) : (
            <div className="space-y-2.5 text-xs">
              {selectedDependency && (
                <section aria-label={isMemoryDependency ? '选中的读写依赖' : '选中的同步关系'} className="space-y-1.5 border-b border-slate-200 pb-2 dark:border-slate-700">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-2">
                    <strong>{isMemoryDependency ? '读写依赖' : selectedDependency.syncType === 'CROSS_CORE' ? '跨核同步' : '核内同步'}</strong>
                    <span className="font-mono text-[10.5px] break-all">{isMemoryDependency
                      ? selectedDependency.reasons.map(({kind, memory}) => `${memory} · ${kind}（${HAZARD_LABELS[kind]}）`).join('、')
                      : selectedDependency.label}</span>
                  </div>
                  {([[isMemoryDependency ? '先访问' : '发送端', selectedDependency.fromEventId],
                     [isMemoryDependency ? '后访问' : '接收端', selectedDependency.toEventId]] as const).map(([role, id]) => {
                    const event = getEventById(id);
                    return event && (
                      <div key={role} className="flex items-baseline gap-2">
                        <span className="shrink-0 text-slate-500 dark:text-slate-400">{role}</span>
                        <button type="button" onClick={() => onSelectEvent(event)}
                          className="min-w-0 text-left break-all font-mono text-blue-700 hover:underline dark:text-blue-300">
                          {event.name} · #{id}
                        </button>
                      </div>
                    );
                  })}
                </section>
              )}
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-mono font-semibold text-[13px] text-slate-900 dark:text-white truncate">
                  {selectedEvent.name}
                </span>
                <span
                  className="shrink-0 text-[11px] font-mono font-semibold"
                  style={{ color: PIPE_COLORS[selectedEvent.pipe] }}
                >
                  {selectedTrack?.group} · {selectedEvent.pipe}
                </span>
              </div>

              {/* Section A: Raw CANN Measured Fields */}
              <div className="pt-1.5 border-t border-slate-100 dark:border-slate-800 space-y-1">
                <div className="flex items-center justify-between text-[10.5px]">
                  <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                    {hasTiming ? 'CANN 指令周期' : '静态指令步序'}
                  </span>
                  <span className="font-mono text-slate-400 tabular-nums">
                    {selectedEvent.pc ? `PC ${selectedEvent.pc}` : '静态步进'}
                    {selectedEvent.microOpCount && selectedEvent.microOpCount > 1
                      ? ` · 折叠 ${selectedEvent.microOpCount} 微指令`
                      : ''}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 font-mono text-[10.5px] tabular-nums py-1">
                  <div>
                    <div className="text-[10px] text-slate-400 font-sans">Start</div>
                    <div className="font-semibold text-slate-800 dark:text-slate-100">
                      {hasTiming ? captureTime(selectedEvent.cycleStart) : `${fmtTime(selectedEvent.start)} step`}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-400 font-sans">End</div>
                    <div className="font-semibold text-slate-800 dark:text-slate-100">
                      {selectedEvent.timestampOnly ? '未采集' : hasTiming ? captureTime(selectedEvent.cycleEnd) : `${fmtTime(selectedEvent.end)} step`}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-slate-400 font-sans">Duration</div>
                    <div className="font-semibold text-blue-600 dark:text-blue-400">
                      {hasTiming && !selectedEvent.timestampOnly ? captureTime(selectedEvent.cycleEnd - selectedEvent.cycleStart) : '未采集'}
                    </div>
                  </div>
                </div>

                {selectedEvent.mnemonic && (
                  <div className="flex items-center justify-between text-[10.5px] font-mono text-slate-600 dark:text-slate-300">
                    <span className="font-sans text-slate-400">原始微指令</span>
                    <span className="truncate ml-2">{selectedEvent.mnemonic}</span>
                  </div>
                )}
                {selectedEvent.traceLane && <div className="text-[10.5px]">原始流水 · {selectedEvent.traceLane}</div>}
                {gmInstruction && <div className="text-[10.5px]" aria-label="GM 指令访问">{gmInstruction}</div>}
                {!!selectedEvent.localAccessHints?.length && (
                  <div className="text-[10.5px]" aria-label="片上访问提示">
                    {selectedEvent.localAccessHints.some(h => h.bytes !== undefined) ? 'CAModel 操作数解码' : selectedEvent.inferredUbBytes ? '编译与指令推算' : '片上访问提示'} · {selectedEvent.localAccessHints.map(h => {
                      if (h.buffer) {
                        const starts = h.candidateOffsetsBytes ?? (h.offsetBytes == null ? [] : [h.offsetBytes]);
                        return [h.mem, accessLabel(h), starts.map(n => '0x' + n.toString(16)).join(' / ')].filter(Boolean).join(' ');
                      }
                      const bytes = ubOperandBytes(selectedEvent, h);
                      return `${h.mem} ${h.direction === 'read' ? '读' : '写'}${h.offsetBytes == null ? '' : ` @0x${h.offsetBytes.toString(16)}`} · ${bytes === undefined ? '字节未知' : `${bytes} B`}`;
                    }).join(' · ')}
                  </div>
                )}
                {selectedEvent.waitDurationCycles !== undefined && <div className="text-[10.5px]">
                  WAIT 耗时 {selectedEvent.waitDurationCycles} cyc · 硬件停顿 {selectedEvent.realStallCycles == null ? '未采集' : `${selectedEvent.realStallCycles} cyc`}
                </div>}
              </div>

              {instructionProfile && <section aria-label="CAModel 指令周期" title={instructionProfile.profile}
                className="space-y-1 border-t border-slate-200 pt-2 text-[11px] dark:border-slate-800">
                <div className="font-semibold">CAModel 周期 · Block {instructionProfile.blockId} · {selectedTrack?.group}</div>
                {pcSample ? <>
                  <div className="text-slate-500">{selectedEvent.pc} · 仿真复测执行 {pcSample.executions} 次，按 PC 累计（cyc）</div>
                  <dl className="grid grid-cols-3 gap-1">{(['CcuCycles', 'ICacheCycles', 'ScalarCycles'] as const).map(key =>
                    <div key={key}><dt className="text-slate-500">{key}</dt><dd className="font-mono tabular-nums">{pcSample[key] ?? '未采集'}</dd></div>)}</dl>
                </> : <p className="text-slate-500">{(selectedEvent.microOpCount ?? 1) > 1 ? '折叠事件含多条指令，请展开后查看。' : '该 PC 无周期记录。'}</p>}
              </section>}
              {/* Section B: Engine Derived Fields */}
              <div className="pt-1.5 border-t border-slate-100 dark:border-slate-800 space-y-1 text-[10.5px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-700 dark:text-amber-400">
                    引擎自动推算字段
                  </span>
                  <span className="font-mono text-slate-400">
                    {audit.inferredIterations ? `Iter #${selectedEvent.iterId} · ${selectedEvent.slot}` : '静态指令 · 迭代未知'}
                  </span>
                </div>

                <div className="flex items-center justify-between font-mono">
                  <span className="font-sans text-slate-400">{selectedEvent.controlOperation ? '指令作用' : '目标存储 / 语义流'}</span>
                  <span className="text-slate-700 dark:text-slate-200 truncate ml-2">
                    {selectedEvent.controlOperation ?? (targetBufInfo
                      ? `${targetBufInfo.id} ${targetBufInfo.bytesStr}`
                      : selectedEvent.dstBuf || streamColor(selectedEvent.stream).name)}
                  </span>
                </div>

                {selectedEvent.routes && selectedEvent.routes.length > 0 && (
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-sans text-slate-400 shrink-0">推算总线通路</span>
                    <span className="text-slate-600 dark:text-slate-300 truncate ml-2">
                      {selectedEvent.routes.join(', ')}
                    </span>
                  </div>
                )}
                {selectedEvent.memoryInference && <div>{selectedEvent.memoryInference}</div>}
              </div>

              {/* Stall Attribution Box */}
              {selectedEvent.stallDur > 0 && selectedEvent.stallReason && (
                <div className="rounded-md bg-rose-50/80 dark:bg-rose-950/35 border border-rose-200 dark:border-rose-900/70 p-2 text-[10.5px] text-rose-700 dark:text-rose-300">
                  <div className="font-semibold flex items-center justify-between gap-2">
                    <span>停顿归因 ({selectedEvent.stallDur} cyc)</span>
                    <span className="font-mono text-[10px] font-normal opacity-80">
                      {selectedEvent.stallAttribution === 'heuristic_bandwidth'
                        ? '超基线启发式'
                        : selectedEvent.stallAttribution === 'hardware_counter'
                        ? 'RealStallCycles 计数器'
                        : 'FIFO 回溯配对'}
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono leading-snug">{selectedEvent.stallReason}</div>
                </div>
              )}

              {/* FIFO Reconstructed Sync Edges */}
              {memoryEdges.length > 0 && (
                <div className="space-y-1.5 pt-1 border-t border-slate-100 dark:border-slate-800">
                  {['上游', '下游'].map(direction => {
                    const up = direction === '上游';
                    const edges = memoryEdges.filter(e => (up ? e.toEventId : e.fromEventId) === selectedEvent.id);
                    if (!edges.length) return null;
                    return (
                      <div key={direction}>
                        <div className="text-[10px] text-blue-700 dark:text-blue-300 mb-1">{direction}读写依赖 · 推算</div>
                        <div className="flex flex-wrap gap-1">
                          {edges.map(edge => {
                            const linked = getEventById(up ? edge.fromEventId : edge.toEventId)!;
                            const summary = edge.reasons.map(r => `${r.kind} ${r.memory}`).join(' · ');
                            return (
                              <button key={linked.id} type="button" onClick={() => onSelectEvent(linked)}
                                title={`${linked.pc ?? ''} · ${fmtTime(linked.start)} ${unitLabel} · ${summary}\nRAW 写后读，WAR 读后写，WAW 写后写。UB 按编译分配范围推算。`}
                                className="rounded border border-blue-300/60 bg-blue-50 dark:bg-blue-950 text-blue-700 dark:text-blue-300 px-1.5 py-0.5 text-[10px] font-mono cursor-pointer">
                                {up ? '←' : '→'} {linked.mnemonic ?? linked.name} · {summary} · {fmtTime(linked.start)} {unitLabel}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="space-y-1.5 pt-1 border-t border-slate-100 dark:border-slate-800">
                <div>
                  <div className="text-[10px] font-medium text-slate-400 mb-1">
                    上游同步触发 (FIFO 配对 SetFlag)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {upstreamEdges.length === 0 ? (
                      <span className="text-[10.5px] text-slate-400">无前驱同步边</span>
                    ) : (
                      upstreamEdges.map((edge) => {
                        const linked = getEventById(edge.fromEventId);
                        if (!linked) return null;
                        const isCross = edge.syncType === 'CROSS_CORE';
                        return (
                          <button
                            key={`${edge.fromEventId}-${edge.toEventId}-${edge.label}`}
                            type="button"
                            onClick={() => onSelectEvent(linked)}
                            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition cursor-pointer ${
                              isCross
                                ? 'bg-rose-50 dark:bg-rose-950/40 border-rose-200 dark:border-rose-800 text-rose-700 dark:text-rose-300 hover:bg-rose-100'
                                : 'bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-800 text-amber-700 dark:text-amber-300 hover:bg-amber-100'
                            }`}
                          >
                            ← {linked.name} ({edge.label})
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>

                <div>
                  <div className="text-[10px] font-medium text-slate-400 mb-1">
                    下游同步等待 (FIFO 配对 WaitFlag)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {downstreamEdges.length === 0 ? (
                      <span className="text-[10.5px] text-slate-400">无后继同步边</span>
                    ) : (
                      downstreamEdges.map((edge) => {
                        const linked = getEventById(edge.toEventId);
                        if (!linked) return null;
                        const isCross = edge.syncType === 'CROSS_CORE';
                        return (
                          <button
                            key={`${edge.fromEventId}-${edge.toEventId}-${edge.label}`}
                            type="button"
                            onClick={() => onSelectEvent(linked)}
                            className={`px-2 py-0.5 rounded text-[10px] font-mono border transition cursor-pointer ${
                              isCross
                                ? 'bg-rose-50 dark:bg-rose-950/40 border-rose-200 dark:border-rose-800 text-rose-700 dark:text-rose-300 hover:bg-rose-100'
                                : 'bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-800 text-amber-700 dark:text-amber-300 hover:bg-amber-100'
                            }`}
                          >
                            → {linked.name} ({edge.label})
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div
          role="separator" aria-orientation="horizontal" aria-label="调整指令详情与源码区域高度"
          aria-controls="inspector-instruction-details" aria-valuemin={15} aria-valuemax={85}
          aria-valuenow={Math.round(detailPercent)} tabIndex={0}
          title="上下拖动调整指令详情与源码区域高度"
          className="splitter-h shrink-0 touch-none select-none active:bg-blue-500 focus-visible:outline-blue-500"
          onPointerDown={e => {
            if (!e.isPrimary || e.button !== 0) return;
            dragOffset.current = e.clientY - e.currentTarget.getBoundingClientRect().top;
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={e => {
            if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
            const rect = splitContainer.current?.getBoundingClientRect();
            if (rect?.height) resizeDetails(100 * (e.clientY - rect.top - dragOffset.current) / rect.height);
          }}
          onKeyDown={e => {
            if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
            e.preventDefault();
            resizeDetails(detailPercent + (e.key === 'ArrowUp' ? -2 : 2));
          }}
        />

        {/* Bidirectional HIVM / PTO IR Code Viewer */}
        <div className="flex-1 flex flex-col min-h-0">
          <div className="px-3 py-1.5 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/90 flex items-center justify-between gap-2 shrink-0">
            {tritonSource?.lines.length ? (
              <div role="group" aria-label="源码视图" className="flex gap-1 text-[11px] shrink-0">
                {(['ir', 'triton'] as const).map(view => (
                  <button key={view} type="button" aria-pressed={sourceView === view} onClick={() => setSourceOverride({ event: selectedEvent, view })}
                    className="px-2 py-0.5 rounded aria-pressed:bg-blue-100 aria-pressed:text-blue-700 dark:aria-pressed:bg-blue-950 dark:aria-pressed:text-blue-300">
                    {view === 'ir' ? compiledLabel : sourceLabel}
                  </button>
                ))}
              </div>
            ) : <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-300 truncate">
              {hasIrMapping ? 'IR 源码联动' : 'IR 源码'}
            </span>}
            {!showTriton && liveLineCount > 0 && (
              <span className="text-[10px] text-emerald-600 dark:text-emerald-400 tabular-nums">
                {liveLineCount} 行活跃
              </span>
            )}
            <span aria-label="当前源码文件" className="text-[10px] font-mono text-slate-400 truncate">
              {showTriton ? tritonSource.fileName : irLines.length > 0 ? irFileName : ''}
            </span>
          </div>

          <SourceViewerTools key={showTriton ? `source:${tritonSource.fileName}` : `ir:${irFileName}`}
            lines={showTriton ? tritonSource.lines : irText} label={showTriton ? sourceLabel : compiledLabel}>
          {match => showTriton ? (
            <>
              <div className="px-3 py-1 text-[11px] border-b border-slate-200 dark:border-slate-800">
                {sourceLine ? (
                  <div className="flex flex-wrap gap-x-3 gap-y-1 items-center">
                    {callsiteFrames && <span className="text-amber-700 dark:text-amber-300" aria-label="源码映射类型"
                      title={callsiteFrames.map(frame => `${frame.file}:${frame.line}:${frame.column}`).join('\n')}>
                      调用点（非实现行）
                    </span>}
                    <label>关联 {compiledLabel} <select aria-label={"关联 " + compiledLabel + " 行"} value={activeIrLine ?? ''} onChange={e => selectSourceLine(Number(e.target.value))}>
                      {irBySource.get(sourceLine)?.map(line => <option key={line} value={line}>第 {line} 行</option>)}
                    </select></label>
                    {sourceEvents.length ? (
                      <label className="flex max-w-full items-center gap-1"><span className="shrink-0">指令 ({sourceEvents.length})</span>
                        <select aria-label="关联泳道指令" className="min-w-0 truncate" value={selectedEvent?.id ?? ''}
                          onChange={e => { const ev = getEventById(Number(e.target.value)); if (ev) onSelectEvent(ev); }}>
                          {!sourceEvents.some(ev => ev.id === selectedEvent?.id) && <option value="">选择指令</option>}
                          {sourceEvents.map(ev => <option key={ev.id} value={ev.id}>{ev.name} · #{ev.id} · IR {ev.irLine}</option>)}
                        </select>
                      </label>
                    ) : <span className="text-slate-500">无关联泳道指令</span>}
                  </div>
                ) : <span className="text-slate-500">{activeIrLine || selectedEvent ? '当前指令或 IR 行无 ' + sourceLabel + ' 位置' : '未选中源码行'}</span>}
              </div>
              <div tabIndex={0} className="select-text flex-1 min-h-0 overflow-auto font-mono text-[10.5px] py-1.5 bg-slate-50/40 dark:bg-slate-950/60">
                {pythonRows.map((code, index) => {
                  const line = index + 1;
                  const candidates = irBySource.get(line);
                  const pick = () => {
                    if (candidates) selectSourceLine(candidates.find(ir => mappedIrLines.has(ir)) ?? candidates[0]);
                  };
                  return <div key={line} data-source-line={line} ref={sourceLine === line ? sourceRow : undefined}
                    aria-current={sourceLine === line ? 'location' : undefined}
                    className={`ir-line ir-source-row ${sourceLine === line ? 'active' : ''}`}
                    role={candidates ? 'button' : undefined} tabIndex={candidates ? 0 : undefined}
                    aria-label={candidates ? `定位 ${sourceLabel} 第 ${line} 行` : undefined}
                    onClick={candidates ? () => { if (window.getSelection()?.isCollapsed !== false) pick(); } : undefined} onKeyDown={candidates ? e => {
                      if (e.key === 'Enter') { e.preventDefault(); pick(); }
                    } : undefined}>
                    <SourceCode tokens={code} match={match?.line === line ? match : undefined} />
                  </div>;
                })}
              </div>
            </>
          ) : irLines.length === 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center p-5 text-center gap-2.5 bg-slate-50/40 dark:bg-slate-950/50">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                数据包未包含 IR 源码
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed max-w-[240px]">
                导入含编译器 IR 的数据包可查看源码。
              </p>
              <button
                type="button"
                onClick={onOpenDataModal}
                className="mt-1 px-3 py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-medium transition cursor-pointer"
              >
                切换含编译表数据 / 导入 JSON
              </button>
            </div>
          ) : (
            <div ref={irScrollRef} tabIndex={0} className="select-text flex-1 min-h-0 overflow-auto font-mono text-[10.5px] leading-relaxed py-1.5 bg-slate-50/40 dark:bg-slate-950/60"
              onClick={event => {
                if (window.getSelection()?.isCollapsed === false) return;
                const row = (event.target as Element).closest<HTMLElement>('[data-ir-line][role="button"]');
                if (row) onClickIrLine(Number(row.dataset.irLine));
              }}
              onKeyDown={event => {
                if (event.key !== 'Enter') return;
                const row = (event.target as Element).closest<HTMLElement>('[data-ir-line][role="button"]');
                if (row) {
                  event.preventDefault();
                  onClickIrLine(Number(row.dataset.irLine));
                }
              }}>
              {!hasIrMapping && <div className="px-2 pb-1.5 text-slate-500">只读 · 无 PC 行号映射</div>}
              {selectedEvent && !selectedEvent.irLine && <div className="px-2 pb-1.5 text-slate-500">当前指令无 IR 位置</div>}
              {selectedEvent?.irLine && entrySource && !sourceLine && <div className="px-2 pb-1.5 text-slate-500">当前指令无 {sourceLabel} 位置</div>}
              <IrListing lines={irLines} textLines={irText} linkedLines={linkedIrLines} match={match}
                active={activeIrLine} live={liveIrLines} />
            </div>
          )}
          </SourceViewerTools>
        </div>
      </div>

      {/* TAB 2: On-Chip Buffer Version Tracker (Replay-Derived) */}
      <div className={`${activeTab === 'buf' ? 'flex' : 'hidden'} flex-1 flex-col min-h-0 overflow-hidden`}>
        {!hasStaticMemoryPlan && !Array.from(bufStates.values()).some(st => st.physicalBands?.some(b => b.stream)) ? (
          <div className="flex-1 flex flex-col items-center justify-center p-5 text-center gap-2.5 bg-slate-50/40 dark:bg-slate-950/50">
            <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
              缺少编译期 PlanMemory 静态偏移表
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed max-w-[240px]">
              片上缓存版本状态通过「PlanMemory 静态槽位 + Trace 读写回放」推算得出。当前仅含裸 Trace，无法反演具体张量槽位。
            </p>
            <button
              type="button"
              onClick={onOpenDataModal}
              className="mt-1 px-3 py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white text-[11px] font-medium transition cursor-pointer"
            >
              配置数据源
            </button>
          </div>
        ) : (
          <>
            <div className="px-2.5 py-2 border-b border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/80 flex items-center gap-1 shrink-0">
              {(
                [
                  ['all', '全部'],
                  ['active', '仅活跃'],
                  ['aic', 'AIC'],
                  ['aiv0', 'AIV 0'],
                  ['aiv1', 'AIV 1'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => onBufFilterChange(id)}
                  className={`px-2 py-0.5 rounded text-[10.5px] font-medium transition cursor-pointer ${
                    bufFilter === id
                      ? 'bg-blue-600 text-white'
                      : 'bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-y-auto min-h-0">
              <table className="w-full text-left border-collapse text-[10.5px]">
                <thead className="sticky top-0 z-10 bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 font-semibold border-b border-slate-200 dark:border-slate-700">
                  <tr>
                    <th className="py-1.5 px-2">缓冲区 · 静态偏移</th>
                    <th className="py-1.5 px-1">推算版本</th>
                    <th className="py-1.5 px-1">回放状态</th>
                    <th className="py-1.5 px-1">覆盖前</th>
                    <th className="py-1.5 px-1.5">已提交</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono text-[10px]">
                  {filteredBuffers.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="py-6 text-center text-slate-400 font-sans">
                        当前筛选下无缓冲区
                      </td>
                    </tr>
                  ) : (
                    filteredBuffers.map((b) => {
                      const st = bufStates.get(b.id);
                      if (!st) return null;
                      const bands = st.physicalBands;
                      const bytes = b.addressKiB ? (b.addressKiB[1] - b.addressKiB[0]) * 1024 : 0;
                      const firstStream = bands?.find(band => band.stream)?.stream;
                      const col = bands ? (firstStream && streamColor(firstStream).hex)
                        : b.addressKiB && st.progress === 0 ? undefined : streamColor(st.buf.stream).hex;
                      const written = bands?.reduce((n, band) => n + (band.filled ? band.bytes : 0), 0) ?? 0;
                      const pending = bands?.reduce((n, band) => n + (!band.filled && band.stream ? band.bytes : 0), 0) ?? 0;
                      const isSel = selectedBufId === b.id;
                      return (
                        <tr
                          key={b.id}
                          data-buffer-id={b.id}
                          onClick={() => onClickBufferRow(b.id, st.activeEvent)}
                          className={`cursor-pointer transition ${
                            isSel
                              ? 'bg-blue-50 dark:bg-blue-950/40'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                          }`}
                        >
                          <td className="py-1.5 px-2 font-semibold text-slate-800 dark:text-slate-100">
                            <span
                              className="inline-block w-2 h-2 rounded-[2px] mr-1 align-middle bg-[#cbd5e1] dark:bg-[#475569]"
                              style={{ backgroundColor: col }}
                            />
                            {b.id}
                            <div className="text-[9px] text-slate-400 font-normal">{b.bytesStr}</div>
                            {bands && bytes > 0 && (
                              <div aria-label="片上槽位填充" className="relative mt-1 h-1.5 w-24 overflow-hidden rounded-sm bg-slate-100 dark:bg-slate-800">
                                {bands.map((band, i) => <span key={i}
                                  className="absolute inset-y-0 bg-[#cbd5e1] dark:bg-[#475569]"
                                  style={{left: `${100 * band.offsetBytes / bytes}%`, width: `${100 * band.bytes / bytes}%`}}
                                  title={`${band.stream ? streamColor(band.stream).name : '无数据'} · ${band.bytes} B`}>
                                  {band.stream && <span className={`block h-full ${band.filled ? '' : 'opacity-40 dark:opacity-[0.52]'}`}
                                    style={{backgroundColor: streamColor(band.stream).hex}} />}
                                </span>)}
                              </div>
                            )}
                          </td>
                          <td className="py-1.5 px-1 text-slate-800 dark:text-slate-100">
                            {st.latestWrite}
                          </td>
                          <td className="py-1.5 px-1">
                            {st.status === 'writing' ? (
                              <span style={{ color: col }} className="font-semibold">
                                写入中{st.irLine ? `·L${st.irLine}` : ''}
                              </span>
                            ) : st.activeReaders > 0 ? (
                              <span style={{ color: col }} className="font-semibold">
                                读取中
                              </span>
                            ) : st.status === 'committed' ? (
                              <span className="text-slate-700 dark:text-slate-200">已提交</span>
                            ) : written > 0 ? (
                              <span className="text-slate-700 dark:text-slate-200">{written === bytes ? '全部已写' : '部分已写'}</span>
                            ) : (
                              <span className="text-slate-400">{pending ? '张量预占' : '预留'}</span>
                            )}
                            {bands && (written > 0 || pending > 0) ? (
                              <div className="text-[9px] text-slate-500" aria-label="槽位字节">
                                {written > 0 && <div>已写入 {written} B</div>}
                                {pending > 0 && <div>预占 {pending} B</div>}
                              </div>
                            ) : !bands && b.addressKiB && st.progress > 0 && (
                              <div className="text-[9px] text-slate-500" aria-label="版本写入字节推算">
                                {Math.floor(Math.min((b.addressKiB[1] - b.addressKiB[0]) * 1024, st.writeBytes ?? Infinity) * st.progress)} B
                              </div>
                            )}
                          </td>
                          <td className="py-1.5 px-1 text-slate-400">{st.prevVersion}</td>
                          <td className="py-1.5 px-1.5 text-slate-800 dark:text-slate-100">
                            {st.committedVersion}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>

      {/* TAB 3: Live Data Provenance & Reconstruction Audit */}
      <div className={`${activeTab === 'provenance' ? 'flex' : 'hidden'} flex-1 flex-col min-h-0 overflow-y-auto p-3 space-y-3 text-xs`}>
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-100 dark:border-slate-800">
          <span className="font-semibold text-slate-800 dark:text-slate-100">
            推算引擎实时审计
          </span>
          <button
            type="button"
            onClick={onOpenDataModal}
            className="text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
          >
            查看原始报文 / 导入
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2 font-mono text-[10.5px] tabular-nums">
          <div className="p-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40">
            <div className="font-sans text-[10px] text-slate-400">原始微指令 / 逻辑事件</div>
            <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
              {audit.rawMicroOpCount} → {audit.foldedEventCount}
            </div>
          </div>
          <div className="p-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40">
            <div className="font-sans text-[10px] text-slate-400">FIFO 同步边 (核内/跨核)</div>
            <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
              {audit.pairedIntraCoreEdges} / {audit.pairedCrossCoreEdges}
            </div>
          </div>
          <div className="p-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40">
            <div className="font-sans text-[10px] text-slate-400">停顿归因 (Wait / 拥塞)</div>
            <div className="font-semibold text-amber-600 dark:text-amber-400 mt-0.5">
              {audit.attributedWaitStalls} / {audit.attributedBandwidthStalls}
            </div>
          </div>
          <div className="p-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40">
            <div className="font-sans text-[10px] text-slate-400">推算迭代 / Spill 标记</div>
            <div className="font-semibold text-slate-900 dark:text-white mt-0.5">
              {audit.inferredIterations ? `${audit.inferredIterations} 轮` : '迭代未知'} · {audit.taggedSpills} 对
            </div>
          </div>
        </div>

        {audit.warnings.length > 0 && (
          <div className="space-y-1.5">
            {audit.warnings.map((w, i) => (
              <div
                key={i}
                className="p-2 rounded border border-amber-200 dark:border-amber-900/70 bg-amber-50/70 dark:bg-amber-950/30 text-[10.5px] text-amber-800 dark:text-amber-200 leading-relaxed"
              >
                {w}
              </div>
            ))}
          </div>
        )}

        <div className="divide-y divide-slate-100 dark:divide-slate-800 border-t border-slate-100 dark:border-slate-800">
          {provenance.map((row) => {
            const meta = ORIGIN_LABEL[row.origin];
            return (
              <div key={row.field} className="py-2 space-y-0.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium text-[11px] text-slate-800 dark:text-slate-100">
                    {row.field}
                  </span>
                  <span className={`font-mono text-[10px] font-semibold shrink-0 ${meta.cls}`}>
                    {meta.text}
                  </span>
                </div>
                <div className="text-[10px] text-slate-500 dark:text-slate-400 leading-snug">
                  {row.source} · {row.method}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </aside>
  );
}
