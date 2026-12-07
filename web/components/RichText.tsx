import { segments, spanLabel } from "../lib/answer.ts";
import type { Span } from "../lib/types.ts";

type Show = (span: Span) => void;

export function Citations({ spans, onShow }: { spans: Span[]; onShow: Show }) {
  return spans.map((span, i) => <Citation key={i} span={span} onShow={onShow} />);
}

function Citation({ span, onShow }: { span: Span; onShow: Show }) {
  return (
    <button
      type="button"
      className="citation"
      title={`${span.file_path}, lines ${span.start_line}-${span.end_line}`}
      onClick={() => onShow(span)}
    >
      {spanLabel(span)}
    </button>
  );
}

/** Text with `code` names, clickable [path:lines] citations and "unverified" marks. */
export function RichText({ text, onShow }: { text: string; onShow: Show }) {
  return segments(text).map((segment, i) => {
    if (segment.type === "code") return <code key={i}>{segment.text}</code>;
    if (segment.type === "citations") {
      const last = segment.spans.length - 1;
      return (
        <span key={i}>
          <Citations spans={segment.spans.slice(0, last)} onShow={onShow} />
          {/* the punctuation must not wrap onto a line of its own */}
          <span className="nowrap">
            <Citation span={segment.spans[last]} onShow={onShow} />
            {segment.tail}
          </span>
        </span>
      );
    }
    if (segment.type === "unverified")
      return (
        <mark key={i} title="No citation for this sentence passed the checks">
          unverified
        </mark>
      );
    return <span key={i}>{segment.text}</span>;
  });
}
