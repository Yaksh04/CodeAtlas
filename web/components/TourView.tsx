"use client";

import { Background, Controls, MarkerType, ReactFlow } from "@xyflow/react";
import type { Edge, Node } from "@xyflow/react";
import { useEffect, useMemo, useState } from "react";
import { getTour } from "../lib/api.ts";
import { layout } from "../lib/layout.ts";
import { depths, downwards, mainLinks } from "../lib/tour.ts";
import type { Cluster, Definition, Span, Tour, Walkthrough } from "../lib/types.ts";
import { RichText } from "./RichText.tsx";

type Props = {
  repository: string;
  onShow: (span: Span) => void;
  onGraph: (node: string) => void;
};

const short = (name: string) => name.split(".").slice(-2).join(".");
const wholeFile = (file_path: string) => ({ file_path, start_line: 1, end_line: 1 });
const files = (count: number) => (count === 1 ? "1 file" : `${count} files`);

function Definitions({ items, onShow }: { items: Definition[]; onShow: Props["onShow"] }) {
  return items.map((d) => (
    <button key={d.node_id} type="button" className="citation" onClick={() => onShow(d.ref)}>
      {short(d.name)}
    </button>
  ));
}

/** The groups of files and who uses whom. */
function Architecture({ tour, onShow }: { tour: Tour; onShow: Props["onShow"] }) {
  const [chosen, setChosen] = useState<number>(tour.clusters[0]?.id ?? 0);
  const links = useMemo(() => mainLinks(tour.links), [tour]);
  const places = useMemo(() => {
    const ids = tour.clusters.map((c) => `${c.id}`);
    const lines = links.map((l) => ({ source: `${l.source}`, target: `${l.target}` }));
    return downwards(layout(ids, lines));
  }, [tour, links]);
  const nodes = tour.clusters.map(
    (c): Node => ({
      id: `${c.id}`,
      position: places.get(`${c.id}`)!,
      data: { label: `${c.name} (${files(c.files.length)})` },
      className: c.id === chosen ? "node chosen" : "node",
      sourcePosition: "bottom" as Node["sourcePosition"],
      targetPosition: "top" as Node["targetPosition"],
    }),
  );
  const edges = links.map(
    (l): Edge => ({
      id: `${l.source}-${l.target}`,
      source: `${l.source}`,
      target: `${l.target}`,
      label: `${l.weight}`,
      markerEnd: { type: MarkerType.ArrowClosed },
    }),
  );
  const group: Cluster | undefined = tour.clusters.find((c) => c.id === chosen);
  return (
    <section>
      <h2>How it is put together</h2>
      <p className="muted">
        Files that depend on each other are grouped. An arrow points from a group to one it uses
        (the stronger direction only), with the number of uses. Click a group.
      </p>
      <div className="map">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          minZoom={0.2}
          nodesConnectable={false}
          nodesDraggable={false}
          fitViewOptions={{ padding: 0.15 }}
          colorMode="system"
          onNodeClick={(_, node) => setChosen(Number(node.id))}
        >
          <Background />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      {group && (
        <>
          <h3>{group.name}</h3>
          <p>
            <RichText text={group.summary} onShow={onShow} />
          </p>
          {group.key_definitions.length > 0 && (
            <p>
              Start with: <Definitions items={group.key_definitions} onShow={onShow} />
            </p>
          )}
          <details>
            <summary>{files(group.files.length)}</summary>
            <ul>
              {group.files.map((path) => (
                <li key={path}>
                  <button type="button" className="link" onClick={() => onShow(wholeFile(path))}>
                    {path}
                  </button>
                </li>
              ))}
            </ul>
          </details>
        </>
      )}
    </section>
  );
}

function Steps({ walkthrough, onShow, onGraph }: { walkthrough: Walkthrough } & Omit<Props, "repository">) {
  const depth = depths(walkthrough.steps);
  return (
    <ol className="steps">
      {walkthrough.steps.map((step) => (
        <li key={step.number} style={{ marginLeft: `${depth.get(step.number)! * 16}px` }}>
          <p>
            {step.number}.{" "}
            <button type="button" className="link" onClick={() => onShow(step.ref)}>
              <code>{short(step.name)}</code>
            </button>{" "}
            {step.call && (
              <button type="button" className="small" onClick={() => onShow(step.call!)}>
                where it is called
              </button>
            )}{" "}
            <button type="button" className="small" onClick={() => onGraph(step.node_id)}>
              graph
            </button>
          </p>
          <p className="muted">
            <RichText text={step.text} onShow={onShow} />
          </p>
          <pre className="snippet">{step.code}</pre>
        </li>
      ))}
    </ol>
  );
}

/** A guided tour of one repository, built from its code graph. */
export default function TourView({ repository, onShow, onGraph }: Props) {
  const [tour, setTour] = useState<Tour | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stale = false;
    getTour(repository)
      .then((found) => !stale && setTour(found))
      .catch((reason: Error) => !stale && setError(reason.message));
    return () => {
      stale = true;
    };
  }, [repository]);

  if (error) return <p className="error">{error}</p>;
  if (!tour) return <p className="muted">Building the tour…</p>;
  const { checks } = tour;
  return (
    <div className="tour">
      <Architecture tour={tour} onShow={onShow} />
      <section>
        <h2>Walkthroughs</h2>
        <p className="muted">
          Paths from the places where the program is entered, following only calls the analysis is
          sure of. Dynamic calls are missing.
        </p>
        {tour.walkthroughs.length === 0 && <p>No path with more than one step was found.</p>}
        {tour.walkthroughs.map((walkthrough, i) => (
          <details key={i} open={i === 0}>
            <summary>
              <strong>{walkthrough.title}</strong>{" "}
              <span className="muted">{walkthrough.why}</span>
            </summary>
            <Steps walkthrough={walkthrough} onShow={onShow} onGraph={onGraph} />
          </details>
        ))}
      </section>
      <section>
        <h2>What to read in the first week</h2>
        <ol>
          {tour.reading.map((item) => (
            <li key={item.file_path}>
              <button
                type="button"
                className="link"
                onClick={() => onShow(wholeFile(item.file_path))}
              >
                {item.file_path}
              </button>
              <p className="muted">{item.why}</p>
              <Definitions items={item.definitions} onShow={onShow} />
            </li>
          ))}
        </ol>
      </section>
      <p className="muted">
        {tour.model
          ? `Some descriptions were written by ${tour.model.split("|")[0]} and kept only where their citation passed.`
          : "Descriptions come from the code itself; no model was used."}{" "}
        {checks.steps_proposed - checks.steps_dropped} of {checks.steps_proposed} steps passed the
        citation check, which shows the lines are real, not that a description is right.
      </p>
      {tour.notes.map((note) => (
        <p key={note} className="muted">
          {note}
        </p>
      ))}
    </div>
  );
}
