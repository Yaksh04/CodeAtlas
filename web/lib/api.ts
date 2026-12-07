import { sseParser } from "./sse.ts";
import type { ServerEvent } from "./sse.ts";
import type { Graph, Mode, Repository, Tour } from "./types.ts";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "";

async function problem(response: Response): Promise<Error> {
  let detail = "";
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    detail = response.statusText;
  }
  return new Error(`${response.status}: ${detail}`);
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE}${path}`);
  if (!response.ok) throw await problem(response);
  return response.json() as Promise<T>;
}

const repo = (key: string) => `/api/repositories/${encodeURIComponent(key)}`;

export const listRepositories = () => get<Repository[]>("/api/repositories");

export const readFile = (key: string, path: string) =>
  get<{ path: string; text: string; lines: number; truncated: boolean }>(
    `${repo(key)}/file?path=${encodeURIComponent(path)}`,
  );

export const neighbours = (key: string, node: string) =>
  get<Graph>(`${repo(key)}/neighbours?node=${encodeURIComponent(node)}`);

export const getTour = (key: string) => get<Tour>(`${repo(key)}/tour`);

/** Ask a question and hand every event to `on` as it arrives. */
export async function ask(
  repository: string,
  question: string,
  mode: Mode,
  on: (event: ServerEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${BASE}/api/ask`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ repository, question, mode }),
    signal,
  });
  if (!response.ok || !response.body) throw await problem(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parse = sseParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    parse(decoder.decode(value, { stream: true })).forEach(on);
  }
}
