import assert from "node:assert/strict";
import { test } from "node:test";
import { parseCitations, passed, segments, spanLabel } from "../lib/answer.ts";
import { COLUMN, layout, ROW } from "../lib/layout.ts";
import { sseParser } from "../lib/sse.ts";
import { BESIDE, depths, downwards, LEVEL, mainLinks } from "../lib/tour.ts";

const span = (file_path: string, start_line: number, end_line = start_line) => ({
  file_path,
  start_line,
  end_line,
});

test("citations: single, ranges, lists, and a path that carries over", () => {
  assert.deepEqual(parseCitations("a/b.py:10-20"), [span("a/b.py", 10, 20)]);
  assert.deepEqual(parseCitations("`a.py`:7"), [span("a.py", 7)]);
  assert.deepEqual(parseCitations("a.py:1-2, b.py:3"), [span("a.py", 1, 2), span("b.py", 3)]);
  assert.deepEqual(parseCitations("a.py:1-2, 8–9"), [span("a.py", 1, 2), span("a.py", 8, 9)]);
  assert.equal(parseCitations("note: 3 items"), null);
  assert.equal(parseCitations("12"), null);
});

test("an answer is split into text, code, citations and marks without losing anything", () => {
  const answer = "`load` reads rows [pkg/a.py:3-5]. See list[0] and [x: 2 of 3]. Odd [unverified].";
  const found = segments(answer);
  assert.deepEqual(
    found.map((s) => s.type),
    ["code", "text", "citations", "text", "unverified", "text"],
  );
  assert.deepEqual(found[2], { type: "citations", spans: [span("pkg/a.py", 3, 5)], tail: "." });
  assert.match((found[3] as { text: string }).text, /^ See/);
  assert.match((found[3] as { text: string }).text, /list\[0\] and \[x: 2 of 3\]/);
  assert.deepEqual(segments(""), []);
  assert.deepEqual(segments("plain"), [{ type: "text", text: "plain" }]);
});

test("which citations count as passed", () => {
  const cite = (status: "verified" | "location_only" | "bad_file") => ({
    ...span("a.py", 1),
    status,
    found_symbols: [],
  });
  assert.deepEqual(
    [cite("verified"), cite("location_only"), cite("bad_file")].map(passed),
    [true, true, false],
  );
});

test("labels use the file name", () => {
  assert.equal(spanLabel(span("a/b/c.py", 4)), "c.py:4");
  assert.equal(spanLabel(span("c.py", 4, 9)), "c.py:4-9");
});

test("events survive being cut anywhere", () => {
  const stream = 'event: status\ndata: "reading"\n\nevent: tool\r\ndata: {"a":\r\ndata: 1}\r\n\r\n';
  for (let cut = 0; cut <= stream.length; cut++) {
    const parse = sseParser();
    const events = [...parse(stream.slice(0, cut)), ...parse(stream.slice(cut))];
    assert.deepEqual(
      events,
      [
        { kind: "status", data: "reading" },
        { kind: "tool", data: { a: 1 } },
      ],
      `cut at ${cut}`,
    );
  }
  assert.deepEqual(sseParser()("event: half\ndata: 1\n"), []);
});

test("callers sit left of what they call", () => {
  const places = layout(
    ["c", "a", "b", "alone"],
    [
      { source: "a", target: "b" },
      { source: "b", target: "c" },
      { source: "a", target: "c" },
      { source: "a", target: "missing" },
    ],
  );
  assert.equal(places.get("a")!.x, 0);
  assert.equal(places.get("b")!.x, COLUMN);
  assert.equal(places.get("c")!.x, 2 * COLUMN);
  assert.deepEqual(places.get("alone"), { x: 0, y: ROW });
});

test("cycles and self calls end, with every node placed once", () => {
  const ids = ["a", "b", "c"];
  const places = layout(ids, [
    { source: "a", target: "b" },
    { source: "b", target: "c" },
    { source: "c", target: "a" },
    { source: "a", target: "a" },
  ]);
  assert.equal(places.size, 3);
  assert.equal(new Set([...places.values()].map((p) => `${p.x},${p.y}`)).size, 3);
});

test("tour steps are indented under their caller", () => {
  const found = depths([
    { number: 1, parent: null },
    { number: 2, parent: 1 },
    { number: 3, parent: 2 },
    { number: 4, parent: 1 },
  ]);
  assert.deepEqual([...found.values()], [0, 1, 2, 1]);
});

test("the map draws one line per pair of groups, the stronger way", () => {
  const link = (source: number, target: number, weight: number) => ({ source, target, weight });
  assert.deepEqual(mainLinks([link(2, 1, 9), link(1, 2, 3), link(1, 3, 4), link(3, 1, 4)]), [
    link(1, 3, 4),
    link(2, 1, 9),
  ]);
  assert.deepEqual(mainLinks([]), []);
});

test("the map runs downwards, with every other level shifted", () => {
  const across = layout(["a", "b", "c"], [{ source: "a", target: "b" }]);
  const down = downwards(across);
  assert.deepEqual(down.get("a"), { x: 0, y: 0 });
  assert.deepEqual(down.get("b"), { x: BESIDE / 2, y: LEVEL });
  assert.deepEqual(down.get("c"), { x: BESIDE, y: 0 });
});
