// The shapes the API sends. They mirror codeatlas.core.models and codeatlas.api.

export type Mode = "rag" | "agent" | "routed";

export type Repository = {
  key: string;
  repository_id: string;
  commit: string;
  url: string | null;
  files: number;
  chunks: number;
  history: boolean;
};

export type Span = { file_path: string; start_line: number; end_line: number };

export type CitationStatus =
  | "verified"
  | "location_only"
  | "symbol_missing"
  | "outside_evidence"
  | "bad_range"
  | "bad_file";

export type Citation = Span & { status: CitationStatus; found_symbols: string[] };

export type Claim = {
  text: string;
  citations: Citation[];
  needs_support: boolean;
  supported: boolean;
};

export type FoundBy = { stage: string; score: number; via: string | null; from: string | null };

export type Result = Span & { rank: number; name: string; kind: string; found_by: FoundBy[] };

export type ToolCall = {
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  output: string;
  spans: Span[];
  error: string | null;
};

export type Mark = "cited" | "shown" | "related" | "focus" | "caller" | "callee";

export type GraphNode = Span & { id: string; name: string; kind: string; mark: Mark };

export type GraphEdge = {
  source: string;
  target: string;
  type: string;
  confidence: "resolved" | "ambiguous" | "unresolved";
  file_path: string;
  line: number;
};

export type Graph = {
  nodes: GraphNode[];
  edges: GraphEdge[];
  not_shown?: { callers: number; callees: number }; // around one definition
};

export type Answer = {
  question: string;
  text: string;
  abstained: boolean;
  abstain_reason: string | null;
  claims: Claim[];
  evidence: Span[];
  retrieval: Result[];
  tool_calls: ToolCall[];
  route: string | null;
  model: string;
  input_tokens: number | null;
  output_tokens: number | null;
  latency_ms: number;
  cached: boolean;
  llm_calls: number;
  graph: Graph;
};

// A tour (codeatlas.tours.model).
export type Definition = { node_id: string; name: string; kind: string; ref: Span };

export type Cluster = {
  id: number;
  name: string;
  summary: string;
  files: string[];
  key_definitions: Definition[];
  narrated: boolean;
};

export type ClusterLink = { source: number; target: number; weight: number };

export type TourStep = {
  number: number;
  node_id: string;
  name: string;
  ref: Span;
  code: string;
  parent: number | null;
  call: Span | null;
  text: string;
  narrated: boolean;
};

export type Walkthrough = {
  title: string;
  kind: "main" | "command" | "route" | "script" | "api";
  why: string;
  reach: number;
  steps: TourStep[];
};

export type ReadingItem = { file_path: string; why: string; definitions: Definition[] };

export type Tour = {
  clusters: Cluster[];
  links: ClusterLink[];
  walkthroughs: Walkthrough[];
  reading: ReadingItem[];
  checks: {
    steps_proposed: number;
    steps_dropped: number;
    calls_proposed: number;
    calls_dropped: number;
  };
  model: string | null;
  notes: string[];
};
