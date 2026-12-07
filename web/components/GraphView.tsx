"use client";

import { Background, Controls, MarkerType, ReactFlow } from "@xyflow/react";
import type { Edge, Node } from "@xyflow/react";
import { useEffect, useMemo, useState } from "react";
import { layout } from "../lib/layout.ts";
import type { Graph, GraphNode, Span } from "../lib/types.ts";

type Props = {
  graph: Graph | null;
  onShow: (span: Span) => void;
  onExpand: (node: string) => void;
  onReset?: () => void;
};

const short = (name: string) => name.split(".").slice(-2).join(".");

/** Definitions and the calls between them, drawn from the stored code graph only. */
export default function GraphView({ graph, onShow, onExpand, onReset }: Props) {
  const [selected, setSelected] = useState<GraphNode | null>(null);
  useEffect(() => setSelected(null), [graph]);

  const { nodes, edges } = useMemo(() => {
    if (!graph) return { nodes: [] as Node[], edges: [] as Edge[] };
    const places = layout(
      graph.nodes.map((n) => n.id),
      graph.edges,
    );
    return {
      nodes: graph.nodes.map(
        (n): Node => ({
          id: n.id,
          position: places.get(n.id)!,
          data: { label: short(n.name) },
          className: `node ${n.mark}`,
          sourcePosition: "right" as Node["sourcePosition"],
          targetPosition: "left" as Node["targetPosition"],
        }),
      ),
      edges: graph.edges.map(
        (e, i): Edge => ({
          id: `${i}`,
          source: e.source,
          target: e.target,
          label: e.type === "calls" ? undefined : e.type,
          markerEnd: { type: MarkerType.ArrowClosed },
          style: e.confidence === "resolved" ? undefined : { strokeDasharray: "6 4" },
        }),
      ),
    };
  }, [graph]);

  if (!graph) return <p className="empty">Ask a question to see how the code involved connects.</p>;
  if (!graph.nodes.length) return <p className="empty">No functions or classes were involved.</p>;
  return (
    <div className="graph">
      <ul className="legend">
        <li className="cited">cited</li>
        <li className="shown">shown to the model</li>
        <li className="caller">caller</li>
        <li className="callee">called</li>
        <li className="dashed">dashed: a guess</li>
      </ul>
      <div className="canvas">
        <ReactFlow
          key={graph.nodes.map((n) => n.id).join()}
          nodes={nodes}
          edges={edges}
          fitView
          minZoom={0.2}
          nodesConnectable={false}
          colorMode="system"
          onNodeClick={(_, node) => setSelected(graph.nodes.find((n) => n.id === node.id) ?? null)}
          onEdgeClick={(_, edge) => {
            const found = graph.edges[Number(edge.id)];
            onShow({ file_path: found.file_path, start_line: found.line, end_line: found.line });
          }}
        >
          <Background />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <div className="selection">
        {selected ? (
          <>
            <code>{selected.name}</code>
            <button type="button" onClick={() => onShow(selected)}>
              Show code
            </button>
            <button type="button" onClick={() => onExpand(selected.id)}>
              Show callers and callees
            </button>
          </>
        ) : (
          <span className="muted">
            Click a box for its code and neighbours, or a line to see the call.
          </span>
        )}
        {graph.not_shown && graph.not_shown.callers + graph.not_shown.callees > 0 && (
          <span className="muted">
            Not drawn: {graph.not_shown.callers} more caller(s), {graph.not_shown.callees} more
            called.
          </span>
        )}
        {onReset && (
          <button type="button" onClick={onReset}>
            Back to the answer
          </button>
        )}
      </div>
    </div>
  );
}
