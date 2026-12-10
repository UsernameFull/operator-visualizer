import { highlightCode, styleTags, tagHighlighter, tags } from '@lezer/highlight';
import { parser } from '@lezer/python';
import type { SourceToken } from './SourceViewerTools';

const python = parser.configure({
  props: [styleTags({ 'Decorator/VariableName': tags.meta })],
});

const colors = tagHighlighter([
  { tag: [tags.keyword, tags.modifier], class: 'tok-kw' },
  { tag: [tags.function(tags.variableName), tags.function(tags.propertyName), tags.className],
    class: 'text-sky-700 dark:text-sky-300' },
  { tag: tags.meta, class: 'text-fuchsia-700 dark:text-fuchsia-300' },
  { tag: tags.string, class: 'text-emerald-700 dark:text-emerald-300' },
  { tag: [tags.number, tags.bool, tags.null, tags.escape], class: 'tok-var' },
  { tag: tags.comment, class: 'italic text-slate-600 dark:text-slate-400' },
  { tag: tags.propertyName, class: 'text-teal-700 dark:text-teal-300' },
]);

export function highlightPython(lines: readonly string[]): SourceToken[][] {
  if (!lines.length) return [];
  const code = lines.join('\n');
  const rows: SourceToken[][] = [[]];
  highlightCode(code, python.parse(code), colors, (text, className) => {
    const row = rows[rows.length - 1];
    row.push({ text, className });
  }, () => rows.push([]));
  return rows;
}
