// Server-sent events read from a fetch() stream. (The browser's EventSource cannot send a
// POST body, so the stream is parsed here.)

export type ServerEvent = { kind: string; data: unknown };

/** Returns a function that takes the next piece of text and returns the events it completed. */
export function sseParser(): (chunk: string) => ServerEvent[] {
  let pending = "";
  return (chunk) => {
    pending = (pending + chunk).replace(/\r\n/g, "\n");
    const blocks = pending.split("\n\n");
    pending = blocks.pop() ?? ""; // the last block may still be arriving
    const events: ServerEvent[] = [];
    for (const block of blocks) {
      let kind = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) kind = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) events.push({ kind, data: JSON.parse(data.join("\n")) });
    }
    return events;
  };
}
