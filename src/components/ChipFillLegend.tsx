import { useId, useState } from 'react';
import { UB_ACCESS_COLORS } from '../data/chipGeometry';

const states = [
  { label: '空白', caption: '未映射', color: 'bg-slate-100 dark:bg-slate-800', local: '此处没有映射到张量或缓冲区。', gm: '未采集到 GM 分配时，显示空槽。' },
  { label: '灰色', caption: '无数据', color: 'bg-slate-300 dark:bg-slate-600', local: '地址范围已知，当前没有可显示的有效数据。', gm: '位于张量范围外，或位于跨行搬运的行间空隙。' },
  { label: '浅彩色', caption: '预占', color: 'bg-emerald-600/40 dark:bg-emerald-600/50', local: '范围已预留或推算有张量占用，已写入的字节数未知。', gm: '分配或访问范围已知，DMA 尚未覆盖这些字节。' },
  { label: '彩色（实色）', caption: '有数据', color: 'bg-emerald-600', local: '数据已初始化，或根据写入进度推算已写到这里。', gm: '截至当前时刻，DMA 已读过或写过这些字节。', note: '颜色区分张量用途，实色宽度表示字节数。深灰实色表示用途尚未解析。' },
  { label: 'L1 或 UB 读取', caption: '读取', dot: UB_ACCESS_COLORS.read, local: '蓝点标出当前正在读取的 L1 或 UB 槽位。' },
  { label: 'L1 或 UB 写入', caption: '写入', dot: UB_ACCESS_COLORS.write, local: '橙点标出当前正在写入的 L1 或 UB 槽位。' },
];

export function ChipFillLegend() {
  const id = useId();
  const [tip, setTip] = useState<{ index: number; left: number; top: number } | null>(null);
  const show = (index: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    setTip({ index, top: rect.bottom + 4, left: Math.max(8, Math.min(rect.left, document.documentElement.clientWidth - 288)) });
  };
  const state = tip && states[tip.index];
  return <div role="group" aria-label="填充说明" className="inline-flex shrink-0 items-center gap-2">
    {states.map(({ label, color, caption, dot }, index) => (
      <button key={label} type="button" aria-label={`${caption}（${label}）`} aria-describedby={tip?.index === index ? id : undefined}
        className="inline-flex h-6 items-center gap-1 whitespace-nowrap rounded bg-transparent text-[10.5px] text-slate-600 dark:text-slate-300 cursor-help focus-visible:outline-blue-500"
        onMouseEnter={e => show(index, e.currentTarget)} onMouseLeave={() => setTip(null)}
        onFocus={e => show(index, e.currentTarget)} onBlur={() => setTip(null)}
        onClick={e => show(index, e.currentTarget)} onKeyDown={e => { if (e.key === 'Escape') { e.stopPropagation(); setTip(null); } }}>
        {dot
          ? <span aria-hidden="true" className="size-2.5 rounded-full" style={{ backgroundColor: dot }} />
          : <span aria-hidden="true" className={`size-3.5 rounded-[3px] border border-slate-500/25 ${color}`} />}
        {caption}
      </button>
    ))}
    {tip && state && <div role="tooltip" id={id} style={{ left: tip.left, top: tip.top }}
      className="pointer-events-none fixed z-50 w-[280px] max-w-[calc(100vw-16px)] space-y-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-[11px] leading-relaxed text-slate-700 shadow-md dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
      <strong>{state.label}</strong>
      {state.dot ? <>
        <p>{state.local}</p>
        <p>同一位置同时出现蓝点和橙点，表示此处正在边读边写。</p>
      </> : <>
        <p><strong>片上槽位</strong>　{state.local}</p>
        <p><strong>GM 地址条</strong>　{state.gm}</p>
      </>}
      {state.note && <p>{state.note}</p>}
    </div>}
  </div>;
}
