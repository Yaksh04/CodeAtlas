"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerView } from "../components/AnswerView.tsx";
import { TracePanel } from "../components/TracePanel.tsx";
import { passed } from "../lib/answer.ts";
import { ask, listRepositories, neighbours } from "../lib/api.ts";
import type { ServerEvent } from "../lib/sse.ts";
import type { Answer, Graph, Mode, Repository, Result, Span, ToolCall } from "../lib/types.ts";

// both need a browser window, so they are left out of the pre-rendered page
const CodeViewer = dynamic(() => import("../components/CodeViewer.tsx"), { ssr: false });
const GraphView = dynamic(() => import("../components/GraphView.tsx"), { ssr: false });
const TourView = dynamic(() => import("../components/TourView.tsx"), { ssr: false });

const MODES: { value: Mode; label: string; hint: string }[] = [
  { value: "rag", label: "One search", hint: "Search once, then answer. Fastest." },
  { value: "agent", label: "Agent", hint: "The model explores the code step by step." },
  { value: "routed", label: "Router", hint: "Picks a method to suit the question." },
];

type Trace = { route: string | null; tools: ToolCall[]; retrieval: Result[] };
const NO_TRACE: Trace = { route: null, tools: [], retrieval: [] };

export default function Page() {
  const [repositories, setRepositories] = useState<Repository[] | null>(null);
  const [key, setKey] = useState("");
  const [view, setView] = useState<"ask" | "tour">("ask");
  const [mode, setMode] = useState<Mode>("rag");
  const [question, setQuestion] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [trace, setTrace] = useState<Trace>(NO_TRACE);
  const [tab, setTab] = useState<"code" | "graph">("code");
  const [shown, setShown] = useState<Span | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const running = useRef<AbortController | null>(null);

  useEffect(() => {
    listRepositories()
      .then((found) => {
        setRepositories(found);
        setKey((current) => current || (found[0]?.key ?? ""));
      })
      .catch((reason: Error) => {
        setRepositories([]);
        setError(`Cannot reach the CodeAtlas server (${reason.message}). Is it running?`);
      });
    return () => running.current?.abort();
  }, []);

  const reset = () => {
    setAnswer(null);
    setTrace(NO_TRACE);
    setError(null);
    setGraph(null);
  };

  const show = useCallback((span: Span) => {
    setShown({ ...span });
    setTab("code");
  }, []);

  const onEvent = useCallback(({ kind, data }: ServerEvent) => {
    if (kind === "status") setStatus(data as string);
    else if (kind === "route") setTrace((t) => ({ ...t, route: data as string }));
    else if (kind === "retrieval") {
      setTrace((t) => ({ ...t, retrieval: data as Result[] }));
      setStatus("asking the model");
    } else if (kind === "tool") {
      setTrace((t) => ({ ...t, tools: [...t.tools, data as ToolCall] }));
      setStatus("exploring the code");
    } else if (kind === "error") setError(data as string);
    else if (kind === "answer") {
      const result = data as Answer;
      setAnswer(result);
      setGraph(result.graph);
      const first = result.claims.flatMap((c) => c.citations).find(passed);
      if (first) setShown({ ...first });
    }
  }, []);

  const submit = async () => {
    if (!key || !question.trim() || running.current) return;
    reset();
    setShown(null);
    const controller = new AbortController();
    running.current = controller;
    setStatus("sending the question");
    try {
      await ask(key, question.trim(), mode, onEvent, controller.signal);
    } catch (reason) {
      if (!controller.signal.aborted) setError((reason as Error).message);
    } finally {
      running.current = null;
      setStatus(null);
    }
  };

  const expand = async (node: string) => {
    setTab("graph");
    try {
      setGraph(await neighbours(key, node));
    } catch (reason) {
      setError((reason as Error).message);
    }
  };

  const current = repositories?.find((r) => r.key === key);
  const busy = status !== null;

  return (
    <main>
      <header>
        <h1>CodeAtlas</h1>
        <label>
          <span>Repository</span>
          <select
            value={key}
            disabled={busy || !repositories?.length}
            onChange={(e) => {
              setKey(e.target.value);
              reset();
              setShown(null);
            }}
          >
            {repositories?.map((r) => (
              <option key={r.key} value={r.key}>
                {r.repository_id.replace("__", "/")} @ {r.commit.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
        {current && (
          <p className="muted">
            {current.files} files, {current.chunks} pieces of code
          </p>
        )}
        <div className="views" role="group" aria-label="What to do">
          <button type="button" aria-pressed={view === "ask"} onClick={() => setView("ask")}>
            Ask a question
          </button>
          <button type="button" aria-pressed={view === "tour"} onClick={() => setView("tour")}>
            Tour the code
          </button>
        </div>
      </header>

      {repositories?.length === 0 && !error && (
        <p className="notice">
          No repository is indexed yet. Run <code>codeatlas index &lt;url&gt;</code> and reload.
        </p>
      )}

      <div className="columns">
        <section className="conversation">
          {view === "tour" && (
            <>
              {error && (
                <p className="error" role="alert">
                  {error}
                </p>
              )}
              {key && <TourView key={key} repository={key} onShow={show} onGraph={expand} />}
            </>
          )}
          {/* hidden, not removed, so a question being answered carries on */}
          <div className="asking" hidden={view !== "ask"}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submit();
            }}
          >
            <label htmlFor="question">Question about the code</label>
            <textarea
              id="question"
              rows={3}
              maxLength={2000}
              value={question}
              placeholder="e.g. How is the session cookie signed?"
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void submit();
                }
              }}
            />
            <fieldset disabled={busy}>
              <legend>How to answer</legend>
              {MODES.map((m) => (
                <label key={m.value} title={m.hint} className={mode === m.value ? "on" : ""}>
                  <input
                    type="radio"
                    name="mode"
                    checked={mode === m.value}
                    onChange={() => setMode(m.value)}
                  />
                  {m.label}
                </label>
              ))}
            </fieldset>
            <p className="muted">{MODES.find((m) => m.value === mode)!.hint}</p>
            <div className="actions">
              <button type="submit" className="primary" disabled={busy || !key || !question.trim()}>
                Ask
              </button>
              {busy && (
                <button type="button" onClick={() => running.current?.abort()}>
                  Stop waiting
                </button>
              )}
              <span className="muted" role="status">
                {status ? `${status}…` : ""}
              </span>
            </div>
          </form>

          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {answer && <AnswerView answer={answer} onShow={show} />}
          <TracePanel {...trace} running={busy} onShow={show} />
          </div>
        </section>

        <section className="evidence">
          <nav role="tablist">
            {(["code", "graph"] as const).map((name) => (
              <button
                key={name}
                role="tab"
                aria-selected={tab === name}
                onClick={() => setTab(name)}
              >
                {name === "code" ? "Code" : "Code graph"}
              </button>
            ))}
          </nav>
          {tab === "code" ? (
            <CodeViewer repository={key} span={shown} />
          ) : (
            <GraphView
              graph={graph}
              onShow={show}
              onExpand={expand}
              onReset={answer ? () => setGraph(answer.graph) : undefined}
            />
          )}
        </section>
      </div>
    </main>
  );
}
