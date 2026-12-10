// Render each recorded backend response and capture it with a local Chromium browser.
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright-core");

const labels = {
  bm25: "BM25",
  rag: "Conventional RAG",
  agent: "Agentic tool calling",
  routed: "Routed",
};
const escape = (value) =>
  String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
const span = (item) => `${item.file_path}:${item.start_line}–${item.end_line}`;
const percent = (value) => `${(100 * value).toFixed(1)}%`;

function ranked(results) {
  if (!results.length) return "";
  return `
    <section><h2>Ranked results</h2><table>
    <thead><tr><th>Rank</th><th>Match</th><th>Source</th><th>Retrieval stages</th></tr></thead>
    <tbody>${results.map((item) => `
        <tr><td>${item.rank}</td><td>${escape(item.name || item.kind)}</td>
        <td><code>${escape(span(item))}</code></td>
        <td>${escape(item.found_by.map((stage) => stage.stage).join(" → "))}</td></tr>
      `).join("")}</tbody></table></section>`;
}

function answerSections(answer) {
  const citations = answer.claims.flatMap((claim) => claim.citations);
  const tools = answer.tool_calls.map((call) => `
    <article><h3><code>${escape(call.tool)}(${escape(JSON.stringify(call.args))})</code></h3>
    <p class="meta">${call.ok ? "OK" : "Failed"} · ${call.latency_ms.toFixed(1)} ms</p>
    <pre>${escape(call.output || call.error || "")}</pre></article>`).join("");
  return `
    <section><h2>${answer.abstained ? "Abstention" : "Answer"}</h2>
    <div class="answer">${escape(answer.text)}</div></section>
    ${citations.length ? `<section><h2>Citation checks</h2><ul>${citations.map((cite) =>
      `<li><code>${escape(span(cite))}</code> · ${escape(cite.status)}</li>`).join("")}</ul></section>` : ""}
    ${ranked(answer.retrieval)}
    ${tools ? `<section><h2>Tool trace</h2>${tools}</section>` : ""}`;
}

function pageFor(row, meta) {
  const last = row.events?.at(-1)?.data;
  const answer = row.status === "answer" ? last : null;
  const metrics = [`${row.elapsed_ms.toFixed(1)} ms wall time`];
  if (row.source_coverage !== undefined) metrics.push(`Source coverage ${percent(row.source_coverage)}`);
  if (answer) metrics.push(
    `Citation coverage ${percent(row.citation_coverage)}`,
    `Model calls ${answer.llm_calls} · Tool calls ${answer.tool_calls.length}`,
    ...(answer.route ? [`Route ${answer.route}`] : []),
    `Cache ${answer.cached ? "hit" : "uncached or mixed"}`,
  );
  const content = answer ? answerSections(answer) : row.mode === "bm25" ? ranked(row.results) :
    `<section><h2>Backend error</h2><pre>${escape(last)}</pre></section>`;
  return `<!doctype html><html lang="en"><meta charset="utf-8">
    <title>${escape(row.id)} · ${labels[row.mode]}</title>
    <style>
    *{box-sizing:border-box}
    body{margin:0;background:#ebf1f3;color:#152633;font:17px/1.5 "Segoe UI",Arial,sans-serif}
    main{max-width:1010px;margin:28px auto 35px}
    header{padding:25px 30px;background:#102b3a;color:#fff;border-radius:12px}
    .eyebrow{margin:0;color:#a1dadd;font-size:14px;font-weight:650;letter-spacing:.05em}
    h1{margin:8px 0 12px;font-size:29px;line-height:1.22}
    h2{margin:0 0 12px;font-size:20px}
    h3{margin:0;font-size:15px;overflow-wrap:anywhere}
    header .meta{color:#d1e6ec}
    .meta{margin:0;font-size:14px;color:#465e6c}
    .metrics{display:flex;gap:7px;flex-wrap:wrap;margin-top:16px}
    .metrics span{background:#234a58;border-radius:6px;padding:4px 9px;font-size:13px}
    section{margin:16px 0 0;padding:19px 24px;background:#fff;border:1px solid #cfdee4;border-radius:10px}
    .answer{white-space:pre-wrap;overflow-wrap:anywhere}
    table{width:100%;border-collapse:collapse;font-size:14px;table-layout:auto}
    th,td{border-bottom:1px solid #e0e9ec;padding:7px 8px;vertical-align:top;text-align:left;overflow-wrap:anywhere}
    th{color:#2a4a57;background:#eef5f6}
    ul{margin:0;padding-left:20px}
    code,pre{font-family:Consolas,monospace;font-size:.91em}
    article+article{border-top:1px solid #cfdee4;padding-top:15px;margin-top:15px}
    pre{margin:8px 0 0;padding:12px;background:#f3f7f8;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;line-height:1.38}
    footer{margin:15px 0 0;font-size:13px;color:#465e6c}
    </style><main>
    <header><p class="eyebrow">${escape(row.id.toUpperCase())} · ${escape(row.type.replaceAll("_", " "))} · ${labels[row.mode]}</p>
    <h1>${escape(row.question)}</h1>
    <p class="meta">${row.mode === "bm25" ? "Library.search · BM25" : "POST /api/ask · " + escape(meta.model)}</p>
    <div class="metrics">${metrics.map((metric) => `<span>${escape(metric)}</span>`).join("")}</div></header>
    ${content}
    <footer>CodeAtlas backend benchmark · Flask ${escape(meta.commit.slice(0, 12))} · ${escape(meta.date.slice(0, 10))}</footer>
    </main></html>`;
}

async function main() {
  const [trace, destination, executablePath] = process.argv.slice(2);
  if (!trace || !destination || !executablePath) {
    throw new Error("Usage: node capture_backend_benchmark.cjs <trace.jsonl> <screenshots> <chrome>");
  }
  const records = (await fs.readFile(trace, "utf8")).trim().split("\n").map(JSON.parse);
  const [{ _meta: meta }, ...rows] = records;
  await fs.mkdir(destination, { recursive: true });
  const browser = await chromium.launch({ executablePath, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1080, height: 440 } });
    for (const row of rows) {
      await page.setContent(pageFor(row, meta));
      await page.screenshot({ path: path.join(destination, `${row.id}-${row.mode}.png`), fullPage: true });
    }
  } finally {
    await browser.close();
  }
  console.log(`Captured ${rows.length} backend responses`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
