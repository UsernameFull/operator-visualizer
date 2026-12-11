import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { IRLine } from '../types/pipeline';
import { SourceCode, type SourceMatch } from './SourceViewerTools';

export interface LiveIrLineInfo {
  color: string;
  badges: string[];
}

const BLOCK_SIZE = 32;
type SourceRow = IRLine & { text: string; linked: boolean };
type LiveLines = Record<number, LiveIrLineInfo>;

// Every row keeps its text and keyboard target for browser find, selection and
// PC jumps. Only blocks near the viewport need syntax-highlighted token nodes.
const IrBlock = memo(function IrBlock({ rows, highlighted, selected, live, match }: {
  rows: SourceRow[]; highlighted: boolean; selected?: number; live?: LiveLines; match?: SourceMatch;
}) {
  const block = useRef<HTMLDivElement>(null);
  // Plain rows stay in the DOM for links, keyboard focus and native selection.
  // Only visible tokens and live badges need React reconciliation.
  const cells = useMemo(() => rows.map(({ line, text, linked }) => {
    const element = document.createElement('div');
    element.className = 'ir-line ir-source-row';
    element.dataset.irLine = element.dataset.sourceLine = String(line);
    if (linked) {
      element.setAttribute('role', 'button');
      element.setAttribute('aria-label', `定位第 ${line} 行的指令`);
      element.tabIndex = 0;
    }
    const plain = document.createTextNode(text);
    element.append(plain);
    return { element, plain };
  }), [rows]);
  useLayoutEffect(() => {
    block.current!.replaceChildren(...cells.map(cell => cell.element));
  }, [cells]);

  useLayoutEffect(() => {
    cells.forEach(({ element, plain }, index) => {
      if (highlighted || match?.line === rows[index].line) plain.remove();
      else if (!plain.parentNode) element.prepend(plain);
    });
  }, [cells, rows, highlighted, match]);

  useLayoutEffect(() => {
    if (!live && selected === undefined) return;
    const marked: HTMLDivElement[] = [];
    for (const [index, {line}] of rows.entries()) {
      const info = live?.[line];
      if (!info && selected !== line) continue;
      const {element} = cells[index];
      if (selected === line) {
        element.classList.add('active');
        element.setAttribute('aria-current', 'location');
      }
      if (info) {
        element.classList.add('live');
        element.style.borderLeftColor = info.color;
      }
      marked.push(element);
    }
    return () => {
      for (const element of marked) {
        element.classList.remove('active', 'live');
        element.removeAttribute('aria-current');
        element.style.borderLeftColor = '';
      }
    };
  }, [cells, rows, live, selected]);

  return <div ref={block} data-ir-block={rows[0].line}
    style={{contentVisibility: 'auto', containIntrinsicBlockSize: `auto calc(${rows.length} * (1lh + 4px))`, minWidth: 'max-content'}}>
    {(highlighted || match || live) && rows.map(({line, tokens}, index) => {
      const rowMatch = match?.line === line ? match : undefined;
      const info = live?.[line];
      if (!highlighted && !rowMatch && !info) return null;
      return createPortal(<>
        {(highlighted || rowMatch) && <span><SourceCode tokens={tokens} match={rowMatch} /></span>}
        {info && <span className="ir-live-badge" style={{color: info.color}}>{info.badges.slice(0, 2).join('·')}</span>}
      </>, cells[index].element, line);
    })}
  </div>;
});

export const IrListing = memo(function IrListing({ lines, textLines, linkedLines, active, live, match }: {
  lines: IRLine[]; textLines: readonly string[]; linkedLines: ReadonlySet<number>;
  active: number | null; live: LiveLines; match?: SourceMatch;
}) {
  const listing = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(() => new Set([1]));
  const blocks = useMemo(() => {
    const result: SourceRow[][] = [];
    for (let i = 0; i < lines.length; i += BLOCK_SIZE) {
      result.push(lines.slice(i, i + BLOCK_SIZE).map((row, index) => ({
        ...row, text: textLines[i + index], linked: linkedLines.has(row.line),
      })));
    }
    return result;
  }, [lines, textLines, linkedLines]);

  useEffect(() => {
    const el = listing.current;
    if (!el) return;
    const inView = new Set<number>();
    let trackingSelection = false;
    const updateBlocks = () => {
      const selection = window.getSelection();
      const endpoints: number[] = [];
      if (selection && !selection.isCollapsed) {
        for (const node of [selection.anchorNode, selection.focusNode]) {
          if (!node || !el.contains(node)) continue;
          const element = node instanceof Element ? node : node.parentElement;
          const block = element?.closest<HTMLElement>('[data-ir-block]');
          if (block) endpoints.push(Number(block.dataset.irBlock));
        }
      }
      trackingSelection = endpoints.length > 0;
      setVisible(previous => {
        const next = new Set(inView);
        // Replacing the text nodes at a selection endpoint resets its native column.
        for (const start of endpoints) {
          if (previous.has(start)) next.add(start);
          else next.delete(start);
        }
        return previous.size === next.size && [...next].every(id => previous.has(id)) ? previous : next;
      });
    };
    const onSelectionChange = () => { if (trackingSelection) updateBlocks(); };
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const start = Number((entry.target as HTMLElement).dataset.irBlock);
        if (entry.isIntersecting) inView.add(start);
        else inView.delete(start);
      }
      updateBlocks();
    }, {root: el.parentElement, rootMargin: '160px 0px'});
    for (const block of el.children) observer.observe(block);
    document.addEventListener('selectionchange', onSelectionChange);
    return () => {
      observer.disconnect();
      document.removeEventListener('selectionchange', onSelectionChange);
    };
  }, [blocks]);

  const activeBlocks = new Set(Object.keys(live).map(line => Math.floor((Number(line) - 1) / BLOCK_SIZE)));
  return <div ref={listing}>{blocks.map((rows, i) =>
    <IrBlock key={rows[0].line} rows={rows} highlighted={visible.has(rows[0].line)}
      match={match && match.line >= rows[0].line && match.line <= rows[rows.length - 1].line ? match : undefined}
      selected={active && active >= rows[0].line && active <= rows[rows.length - 1].line ? active : undefined}
      live={activeBlocks.has(i) ? live : undefined} />)}</div>;
});
