"use client";

import Editor, { loader } from "@monaco-editor/react";
import type { Monaco, OnMount } from "@monaco-editor/react";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { readFile } from "../lib/api.ts";
import type { Span } from "../lib/types.ts";

loader.config({ paths: { vs: "/monaco/vs" } }); // see scripts/copy-monaco.mjs

type CodeEditor = Parameters<OnMount>[0];

const dark = "(prefers-color-scheme: dark)";
const useDark = () =>
  useSyncExternalStore(
    (changed) => {
      const query = window.matchMedia(dark);
      query.addEventListener("change", changed);
      return () => query.removeEventListener("change", changed);
    },
    () => window.matchMedia(dark).matches,
    () => false,
  );

/** A file as committed, scrolled to the cited lines, which are highlighted. */
export default function CodeViewer({ repository, span }: { repository: string; span: Span | null }) {
  const [file, setFile] = useState<{ key: string; text: string; truncated: boolean } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const editor = useRef<CodeEditor | null>(null);
  const monaco = useRef<Monaco | null>(null);
  const marks = useRef<ReturnType<CodeEditor["createDecorationsCollection"]> | null>(null);
  const theme = useDark() ? "vs-dark" : "vs";
  const wanted = span ? `${repository}|${span.file_path}` : "";

  useEffect(() => {
    if (!span || !repository) return;
    let stale = false;
    setError(null);
    readFile(repository, span.file_path)
      .then((found) => {
        if (!stale) setFile({ key: wanted, text: found.text, truncated: found.truncated });
      })
      .catch((reason: Error) => !stale && setError(reason.message));
    return () => {
      stale = true;
    };
  }, [wanted]); // eslint-disable-line react-hooks/exhaustive-deps

  const highlight = useCallback(() => {
    const view = editor.current;
    if (!view || !monaco.current || !span || file?.key !== wanted) return;
    const range = new monaco.current.Range(span.start_line, 1, span.end_line, 1);
    marks.current?.clear();
    marks.current = view.createDecorationsCollection([
      {
        range,
        options: {
          isWholeLine: true,
          className: "cited-lines",
          linesDecorationsClassName: "cited-margin",
        },
      },
    ]);
    view.revealRangeInCenterIfOutsideViewport(range);
  }, [span, file, wanted]);

  useEffect(highlight, [highlight]);

  if (!span) return <p className="empty">Choose a citation to see the code it points at.</p>;
  if (error) return <p className="error">{error}</p>;
  return (
    <div className="viewer">
      <p className="path">
        <code>{span.file_path}</code> lines {span.start_line}-{span.end_line}
        {file?.truncated && " (long file, shortened)"}
      </p>
      {file?.key === wanted ? (
        <div className="editor">
          <Editor
            height="100%"
            path={span.file_path}
            value={file.text}
            theme={theme}
            options={{
              readOnly: true,
              minimap: { enabled: false },
              scrollBeyondLastLine: false,
              automaticLayout: true,
              fontSize: 13,
            }}
            onMount={(view, api) => {
              editor.current = view;
              monaco.current = api;
              marks.current = null;
              highlight();
            }}
          />
        </div>
      ) : (
        <p className="empty">Loading…</p>
      )}
    </div>
  );
}
