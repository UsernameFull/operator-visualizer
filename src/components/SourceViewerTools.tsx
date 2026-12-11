import { ChevronDown, ChevronUp, Search } from 'lucide-react';
import { Fragment, memo, useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent, type ReactNode } from 'react';
import type { IRToken } from '../types/pipeline';

export interface SourceToken { text: string; className?: string }
export interface SourceMatch { line: number; start: number; end: number }

export const SourceCode = memo(function SourceCode({ tokens, match }: {
  tokens: readonly (SourceToken | IRToken)[]; match?: SourceMatch;
}) {
  let offset = 0;
  return tokens.map((token, index) => {
    const { text } = token;
    const className = 'kind' in token ? (token.kind === 'plain' ? undefined : `tok-${token.kind}`) : token.className;
    let content: ReactNode = text;
    if (match && match.start < offset + text.length && match.end > offset) {
      const from = Math.max(0, match.start - offset);
      const to = Math.min(text.length, match.end - offset);
      content = <>{text.slice(0, from)}<mark className="source-match">{text.slice(from, to)}</mark>{text.slice(to)}</>;
    }
    offset += text.length;
    return className ? <span key={index} className={className}>{content}</span> :
      typeof content === 'string' ? content : <Fragment key={index}>{content}</Fragment>;
  });
});

function findMatches(lines: readonly string[], query: string): SourceMatch[] {
  if (!query) return [];
  const pattern = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'giu');
  const matches: SourceMatch[] = [];
  lines.forEach((line, index) => {
    for (const hit of line.matchAll(pattern)) {
      matches.push({ line: index + 1, start: hit.index, end: hit.index + hit[0].length });
    }
  });
  return matches;
}

function sourcePosition(node: Node, offset: number, pane: HTMLElement) {
  const element = node instanceof Element ? node : node.parentElement;
  const row = element?.closest<HTMLElement>('[data-source-line]');
  if (!row || !pane.contains(row)) return;
  const prefix = document.createRange();
  prefix.selectNodeContents(row);
  prefix.setEnd(node, offset);
  return { index: Number(row.dataset.sourceLine) - 1, column: prefix.toString().length };
}

function copySelection(event: ClipboardEvent<HTMLDivElement>, lines: readonly string[]) {
  if (event.target instanceof HTMLInputElement) return;
  const selection = window.getSelection();
  if (!selection?.rangeCount || selection.isCollapsed) return;
  const range = selection.getRangeAt(0);
  const start = sourcePosition(range.startContainer, range.startOffset, event.currentTarget);
  const end = sourcePosition(range.endContainer, range.endOffset, event.currentTarget);
  if (!start || !end) return;
  // Browser selection can collapse empty rows and insert breaks between IR blocks.
  const selected = lines.slice(start.index, end.index + 1);
  selected[selected.length - 1] = selected[selected.length - 1].slice(0, end.column);
  selected[0] = selected[0].slice(start.column);
  event.clipboardData.setData('text/plain', selected.join('\n'));
  event.preventDefault();
}

export function SourceViewerTools({ lines, label, children }: {
  lines: readonly string[]; label: string; children: (match?: SourceMatch) => ReactNode;
}) {
  const [query, setQuery] = useState('');
  const [index, setIndex] = useState(0);
  const searchInput = useRef<HTMLInputElement>(null);
  const pane = useRef<HTMLDivElement>(null);
  const matches = useMemo(() => findMatches(lines, query), [lines, query]);
  const current = matches[index] ? index : 0;
  const match = matches[current];
  const step = (delta: number) => {
    if (matches.length) setIndex((current + delta + matches.length) % matches.length);
  };
  const search = (value: string) => { setQuery(value); setIndex(0); };
  useLayoutEffect(() => {
    if (match) pane.current?.querySelector('.source-match')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [match]);

  return <div ref={pane} data-source-searching={query ? true : undefined}
    className="flex flex-1 min-h-0 flex-col" onCopy={e => copySelection(e, lines)} onKeyDown={e => {
    if (lines.length && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') {
      e.preventDefault();
      searchInput.current?.focus();
      searchInput.current?.select();
    }
  }}>
    {lines.length > 0 && <div role="group" aria-label={`${label} 源码工具`}
      className="flex shrink-0 items-center gap-1 border-b border-slate-200 px-2 py-1 text-[11px] dark:border-slate-800">
      <label className="flex min-w-0 flex-1 items-center gap-1 rounded border border-slate-300 px-1.5 focus-within:border-blue-500 dark:border-slate-700">
        <Search size={13} aria-hidden="true" className="shrink-0 text-slate-500" />
        <input ref={searchInput} type="search" value={query} aria-label={`搜索 ${label} 源码`} placeholder={`搜索 ${label}`}
          className="min-w-0 flex-1 bg-transparent py-0.5 outline-none" onChange={e => search(e.target.value)}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing) return;
            if (e.key === 'Enter') { e.preventDefault(); step(e.shiftKey ? -1 : 1); }
            if (e.key === 'Escape') { e.preventDefault(); search(''); }
          }} />
      </label>
      {query && <output aria-label="搜索结果" className="shrink-0 tabular-nums text-slate-500 dark:text-slate-400">
        {matches.length ? `${current + 1}/${matches.length}` : '0/0'}
      </output>}
      <button type="button" title="上一个匹配（Shift+Enter）" aria-label="上一个匹配" disabled={!matches.length}
        className="source-tool-button" onClick={() => step(-1)}><ChevronUp size={15} /></button>
      <button type="button" title="下一个匹配（Enter）" aria-label="下一个匹配" disabled={!matches.length}
        className="source-tool-button" onClick={() => step(1)}><ChevronDown size={15} /></button>
    </div>}
    {children(match)}
  </div>;
}
