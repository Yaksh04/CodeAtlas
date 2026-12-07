import { spanLabel } from "../lib/answer.ts";
import type { Result, Span, ToolCall } from "../lib/types.ts";

type Props = {
  route: string | null;
  tools: ToolCall[];
  retrieval: Result[];
  running: boolean;
  onShow: (span: Span) => void;
};

const STAGES: Record<string, string> = {
  bm25: "keyword",
  exact_name: "exact name",
  dense: "meaning",
  hyde: "rewritten query",
  rrf: "combined",
  graph: "graph neighbour",
  callers: "call site",
  rerank: "re-ranked",
};

function howFound(result: Result) {
  return result.found_by.map((step, i) => (
    <span key={i} className="stage" title={step.score.toFixed(4)}>
      {STAGES[step.stage] ?? step.stage}
      {step.from ? ` of ${step.from}` : ""}
    </span>
  ));
}

/** The path to the answer: the route chosen, each tool step, and each search result. */
export function TracePanel({ route, tools, retrieval, running, onShow }: Props) {
  if (!route && !tools.length && !retrieval.length) return null;
  return (
    <details className="trace" open={running || undefined}>
      <summary>How it was found</summary>
      {route && (
        <p>
          The router treated this as a <strong>{route}</strong> question.
        </p>
      )}
      {tools.length > 0 && (
        <ol className="steps">
          {tools.map((call, i) => (
            <li key={i}>
              <code>
                {call.tool}(
                {Object.entries(call.args)
                  .map(([name, value]) => `${name}=${JSON.stringify(value)}`)
                  .join(", ")}
                )
              </code>
              {!call.ok && <span className="error"> failed: {call.error}</span>}
              <div>
                {call.spans.map((span, j) => (
                  <button key={j} type="button" className="citation" onClick={() => onShow(span)}>
                    {spanLabel(span)}
                  </button>
                ))}
              </div>
              <details>
                <summary>what the model saw</summary>
                <pre>{call.output}</pre>
              </details>
            </li>
          ))}
        </ol>
      )}
      {retrieval.length > 0 && (
        <ol className="results">
          {retrieval.map((result) => (
            <li key={result.rank} value={result.rank}>
              <button type="button" className="link" onClick={() => onShow(result)}>
                {result.name}
              </button>{" "}
              <span className="muted">{spanLabel(result)}</span>
              <div>{howFound(result)}</div>
            </li>
          ))}
        </ol>
      )}
    </details>
  );
}
