import { passed } from "../lib/answer.ts";
import { Citations, RichText } from "./RichText.tsx";
import type { Answer, CitationStatus, Span } from "../lib/types.ts";

const REJECTED: Record<CitationStatus, string> = {
  verified: "",
  location_only: "",
  symbol_missing: "the cited lines do not contain the code named",
  outside_evidence: "the model was never shown these lines",
  bad_range: "the file has no such lines",
  bad_file: "there is no such file",
};

const WHY: Record<string, string> = {
  model: "The model reported that the code shown to it does not answer this.",
  unverifiable: "The model answered, but none of its citations passed the checks.",
  no_evidence: "No code was found to show the model.",
  no_answer: "The agent ran out of attempts without producing an answer.",
};

export function AnswerView({ answer, onShow }: { answer: Answer; onShow: (span: Span) => void }) {
  const citations = answer.claims.flatMap((c) => c.citations);
  const accepted = citations.filter(passed).length;
  const rejected = citations.filter((c) => !passed(c));
  return (
    <article className={answer.abstained ? "answer withheld" : "answer"}>
      <p className="text">
        <RichText text={answer.text} onShow={onShow} />
      </p>
      {answer.abstained && (
        <>
          <p className="muted">{WHY[answer.abstain_reason ?? ""] ?? ""}</p>
          {answer.evidence.length > 0 && (
            <p>
              Closest code found: <Citations spans={answer.evidence.slice(0, 3)} onShow={onShow} />
            </p>
          )}
        </>
      )}
      <footer className="muted">
        <p>
          <strong>
            {accepted} of {citations.length}
          </strong>{" "}
          citations passed. A passing citation points at real code the model saw; it does not prove
          the sentence is true.
        </p>
        {rejected.length > 0 && (
          <details>
            <summary>{rejected.length} rejected and removed</summary>
            <ul>
              {rejected.map((c, i) => (
                <li key={i}>
                  {c.file_path}:{c.start_line}-{c.end_line}: {REJECTED[c.status]}
                </li>
              ))}
            </ul>
          </details>
        )}
        <p>
          {answer.model.split("|")[0]} · {answer.llm_calls} model call(s) ·{" "}
          {answer.input_tokens ?? "?"} in / {answer.output_tokens ?? "?"} out tokens ·{" "}
          {answer.cached ? "from the cache" : `${(answer.latency_ms / 1000).toFixed(1)} s`}
        </p>
      </footer>
    </article>
  );
}
