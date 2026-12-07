// Split an answer into text, code names, citations and "unverified" marks, so each can be drawn.
// The server has already removed every citation that failed its checks. The bracket forms are
// those of codeatlas.verify.citations: [a.py:1-2], [a.py:7], [a.py:1-2, b.py:3], [a.py:1-2, 8-9].

import type { Citation, Span } from "./types.ts";

export const passed = (citation: Citation) =>
  citation.status === "verified" || citation.status === "location_only";

export type Segment =
  | { type: "text"; text: string }
  | { type: "code"; text: string }
  | { type: "citations"; spans: Span[]; tail: string } // tail: punctuation kept with it
  | { type: "unverified" };

const PIECE = /(\[unverified\])|\[([^[\]\n]*:\d+[^[\]\n]*)\]|`([^`\n]+)`/g;
const REFERENCE = /^(?:([^\s:,;]+\.\w+)\s*:\s*)?(\d+)(?:\s*[-–]\s*(\d+))?$/;

/** The citations in one bracket, or null if its contents are not entirely citations. */
export function parseCitations(inner: string): Span[] | null {
  const spans: Span[] = [];
  let path: string | undefined;
  for (const part of inner.replace(/`/g, "").split(/[,;]/)) {
    const match = REFERENCE.exec(part.trim());
    if (!match) return null;
    path = match[1] ?? path;
    if (!path) return null;
    const start = Number(match[2]);
    spans.push({ file_path: path, start_line: start, end_line: Number(match[3] ?? start) });
  }
  return spans;
}

export function segments(answer: string): Segment[] {
  const out: Segment[] = [];
  let done = 0;
  const text = (upTo: number) => {
    if (upTo > done) out.push({ type: "text", text: answer.slice(done, upTo) });
  };
  for (const match of answer.matchAll(PIECE)) {
    const [whole, unverified, bracket, code] = match;
    let segment: Segment | null = null;
    if (unverified) segment = { type: "unverified" };
    else if (code !== undefined) segment = { type: "code", text: code };
    else {
      const spans = parseCitations(bracket);
      if (spans) segment = { type: "citations", spans, tail: "" };
    }
    if (!segment) continue; // an ordinary bracket stays text
    text(match.index);
    out.push(segment);
    done = match.index + whole.length;
    if (segment.type === "citations") {
      segment.tail = /^[.,;:!?)]*/.exec(answer.slice(done))![0];
      done += segment.tail.length;
    }
  }
  text(answer.length);
  return out;
}

export function spanLabel(span: Span): string {
  const name = span.file_path.split("/").pop();
  const lines =
    span.start_line === span.end_line ? span.start_line : `${span.start_line}-${span.end_line}`;
  return `${name}:${lines}`;
}
