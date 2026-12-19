import { Fragment, memo, useState, type ReactNode } from "react";

/**
 * A small, safe markdown renderer for replies (idea from LibreChat: render block by block, so while a reply streams only the
 * last, still-growing block re-renders). It builds React elements only, never HTML strings, so reply text cannot inject markup.
 * Supported: paragraphs, headings, bold, italic, strikethrough, inline code, fenced code (with copy), lists, quotes, tables, rules,
 * links. Links are limited to http(s) and mailto and open in a new tab without a referrer.
 */

const SAFE_URL = /^(https?:\/\/|mailto:)/i;
const INLINE = /(`[^`\n]+`)|(\*\*[^*\n]+?\*\*)|(~~[^~\n]+?~~)|(\[[^\]\n]+\]\([^)\s]+\))|(https?:\/\/[^\s<>)\]]+)|(\*[^*\s][^*\n]*?\*|_[^_\s][^_\n]*?_)/g;

function trimUrl(u: string): [string, string] {
  const m = u.match(/[.,;:!?]+$/);
  return m ? [u.slice(0, -m[0].length), m[0]] : [u, ""];
}

function inline(text: string, depth = 0): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0, k = 0;
  for (const m of text.matchAll(INLINE)) {
    const i = m.index ?? 0;
    if (i > last) out.push(text.slice(last, i));
    const t = m[0];
    if (m[1]) out.push(<code key={k++}>{t.slice(1, -1)}</code>);
    else if (m[2]) out.push(<strong key={k++}>{depth < 3 ? inline(t.slice(2, -2), depth + 1) : t.slice(2, -2)}</strong>);
    else if (m[3]) out.push(<del key={k++}>{t.slice(2, -2)}</del>);
    else if (m[4]) {
      const mm = t.match(/^\[([^\]]+)\]\(([^)\s]+)\)$/)!;
      out.push(SAFE_URL.test(mm[2])
        ? <a key={k++} href={mm[2]} target="_blank" rel="noopener noreferrer nofollow">{mm[1]}</a>
        : <span key={k++}>{mm[1]}</span>);                    // an unsafe link (javascript:, data:, …) shows as plain text
    } else if (m[5]) {
      const [url, tail] = trimUrl(t);
      out.push(<Fragment key={k++}><a href={url} target="_blank" rel="noopener noreferrer nofollow">{url}</a>{tail}</Fragment>);
    } else out.push(<em key={k++}>{depth < 3 ? inline(t.slice(1, -1), depth + 1) : t.slice(1, -1)}</em>);
    last = i + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function Code({ lang, body, open }: { lang: string; body: string; open: boolean }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try { await navigator.clipboard.writeText(body); setCopied(true); window.setTimeout(() => setCopied(false), 1400); } catch { /* clipboard blocked: nothing to do */ }
  };
  return (
    <div className="codeblock">
      <div className="code-head"><span>{lang || "code"}</span>{!open && <button type="button" onClick={copy} aria-label="Copy code">{copied ? "Copied" : "Copy"}</button>}</div>
      <pre><code>{body}</code></pre>
    </div>
  );
}

const FENCE = /^\s*```\s*([\w+#.-]*)\s*$/;
const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const TABLE_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const cells = (row: string) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

/** Split into top-level blocks (blank-line separated, never inside a code fence). */
export function splitBlocks(src: string): string[] {
  const blocks: string[] = [];
  let cur: string[] = [], fence = false;
  for (const line of src.replace(/\r\n?/g, "\n").split("\n")) {
    if (FENCE.test(line)) { if (!fence && cur.length) { blocks.push(cur.join("\n")); cur = []; } fence = !fence; }   // a fence always starts its own block
    if (!fence && line.trim() === "" && !FENCE.test(line)) { if (cur.length) { blocks.push(cur.join("\n")); cur = []; } continue; }
    cur.push(line);
  }
  if (cur.length) blocks.push(cur.join("\n"));
  return blocks;
}

function renderBlock(block: string, streaming: boolean): ReactNode {
  const lines = block.split("\n");
  const f = lines[0].match(FENCE);
  if (f) {
    const closed = lines.length > 1 && FENCE.test(lines[lines.length - 1]);
    return <Code lang={f[1]} body={lines.slice(1, closed ? -1 : undefined).join("\n")} open={streaming && !closed} />;
  }
  const h = lines[0].match(/^(#{1,4})\s+(.*)$/);
  if (h && lines.length === 1) { const Tag = `h${Math.min(4, h[1].length + 1)}` as "h2" | "h3" | "h4"; return <Tag>{inline(h[2])}</Tag>; }
  if (lines.length === 1 && /^\s*([-*_])(\s*\1){2,}\s*$/.test(lines[0])) return <hr />;
  if (lines.every((l) => /^\s*>/.test(l))) return <blockquote>{inline(lines.map((l) => l.replace(/^\s*>\s?/, "")).join("\n"))}</blockquote>;
  if (lines.length >= 2 && lines[0].includes("|") && TABLE_SEP.test(lines[1])) {
    const head = cells(lines[0]);
    return (
      <div className="tablewrap"><table>
        <thead><tr>{head.map((c, i) => <th key={i}>{inline(c)}</th>)}</tr></thead>
        <tbody>{lines.slice(2).map((r, i) => <tr key={i}>{head.map((_, j) => <td key={j}>{inline(cells(r)[j] ?? "")}</td>)}</tr>)}</tbody>
      </table></div>
    );
  }
  if (lines.every((l) => LIST.test(l) || /^\s+\S/.test(l))) {
    const ordered = /\d/.test(lines[0].match(LIST)?.[2] ?? "");
    const items: { depth: number; text: string }[] = [];
    for (const l of lines) {
      const m = l.match(LIST);
      if (m) items.push({ depth: Math.min(3, Math.floor(m[1].length / 2)), text: m[3] });
      else if (items.length) items[items.length - 1].text += "\n" + l.trim();
    }
    const Tag = ordered ? "ol" : "ul";
    return <Tag>{items.map((it, i) => <li key={i} style={it.depth ? { marginLeft: it.depth * 18 } : undefined}>{inline(it.text)}</li>)}</Tag>;
  }
  return <p>{inline(block)}</p>;
}

const Block = memo(function Block({ src, streaming }: { src: string; streaming: boolean }) { return <>{renderBlock(src, streaming)}</>; },
  (a, b) => a.src === b.src && a.streaming === b.streaming);

/** A reply as formatted text. Completed blocks are memoised, so streaming only re-renders the last one. */
export const Markdown = memo(function Markdown({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const blocks = splitBlocks(text);
  return <div className="md">{blocks.map((b, i) => <Block key={i} src={b} streaming={streaming && i === blocks.length - 1} />)}</div>;
});
