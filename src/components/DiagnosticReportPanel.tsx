import { useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import type { CapturePackage } from '../data/importBundle';
import { diagnoseStage, diagnosisCriteria, diagnosticMarkdown } from '../engine/DiagnosticReport';
import type { CannArtifactBundle } from '../types/cann';
import type { TrackDefinition } from '../types/pipeline';

interface Props {
  bundle: CannArtifactBundle;
  capture?: CapturePackage;
  tracks: TrackDefinition[];
}

export function DiagnosticReportPanel({bundle, capture, tracks}: Props) {
  const [scope, setScope] = useState<'current' | 'all'>('current');
  const current = capture?.stages.find(stage => stage.profile === bundle || stage.profile.addressReplay === bundle);
  const stageCount = capture?.stages.length ?? 0;
  const multi = !!current && stageCount > 1;
  const all = multi && scope === 'all';
  const reports = useMemo(() => {
    const stages = all && capture ? capture.stages : [{id: current?.id ?? bundle.kernelName, profile: bundle}];
    return stages.map(stage => diagnoseStage(stage.id, stage.profile, tracks));
  }, [all, bundle, capture, current, tracks]);
  const title = all && capture ? capture.label : reports[0].stage;
  const download = () => {
    const blob = new Blob([diagnosticMarkdown(title, reports)], {type: 'text/markdown;charset=utf-8'});
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${title.replace(/[<>:"/\\|?*\u0000-\u001f]/g, '_').slice(0, 110) || 'ascend'}-诊断报告.md`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <section aria-label="诊断报告预览" className="space-y-4 text-xs leading-relaxed">
    <div className="flex flex-wrap items-center gap-3">
      <h3 className="mr-auto font-semibold text-base">诊断报告</h3>
      {multi && <label className="flex items-center gap-1.5">报告范围
        <select aria-label="报告范围" value={scope} onChange={e => setScope(e.target.value === 'all' ? 'all' : 'current')}
          className="rounded border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1">
          <option value="current">当前函数</option><option value="all">全部 {stageCount} 个函数</option>
        </select>
      </label>}
      <button type="button" onClick={download} className="flex items-center gap-1.5 rounded bg-blue-600 hover:bg-blue-700 px-3 py-1.5 font-medium text-white">
        <Download size={14} />下载 Markdown
      </button>
    </div>
    <p className="text-slate-500 dark:text-slate-400">{diagnosisCriteria}</p>
    {reports.map(report => <article key={report.stage} className="break-words border-t border-slate-200 pt-4 dark:border-slate-700">
      <h4 className="font-semibold text-sm">{report.stage}</h4>
      <p className="font-mono text-slate-500 dark:text-slate-400">{report.kernel} · {report.soc}</p>
      <h5 className="mt-3 font-semibold">采集结果</h5>
      <ul className="mt-1 list-disc space-y-1 pl-5">{report.observations.map(s => <li key={s}>{s}</li>)}</ul>
      <h5 className="mt-4 font-semibold">优化建议</h5>
      {!report.findings.length && <p>暂无针对性的优化建议。</p>}
      {report.findings.map(f => <div key={f.title} className="mt-2 space-y-1 border-l-2 border-blue-400 pl-3">
        <h6 className="font-semibold">{f.title}</h6>
        <p className="text-slate-600 dark:text-slate-400">{f.evidence}</p>
        <p>{f.action}</p><p><strong>复测</strong>　{f.verify}</p>
      </div>)}
    </article>)}
  </section>;
}
