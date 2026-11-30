"use client";

// Interactive force-directed rendering of the knowledge graph (canvas based).
// Import this through `Graph.tsx`, which loads it client-side only (it needs `window`).

import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D, { type ForceGraphMethods, type LinkObject, type NodeObject } from "react-force-graph-2d";
import { communityColor, typeColor, type EntitySummary, type GraphLink } from "@/lib/api";
import { linkKey } from "./linkKey";

export interface GraphCanvasProps {
  nodes: EntitySummary[];
  links: GraphLink[];
  colorBy?: "type" | "community";
  selectedId?: string | null;
  highlightNodes?: Set<string>;
  highlightLinks?: Set<string>; // keys "source|target"
  onNodeClick?: (node: EntitySummary) => void;
  showAllLabels?: boolean;
}

type N = NodeObject<EntitySummary & { __deg: number }>;
type L = LinkObject<N, GraphLink & { __curvature: number }>;

const HTML_ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escapeHtml = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => HTML_ESCAPES[c]);

const idOf = (end: unknown) => (typeof end === "object" && end !== null ? (end as N).id : end) as string;

export default function GraphCanvas({
  nodes, links, colorBy = "type", selectedId, highlightNodes, highlightLinks, onNodeClick, showAllLabels,
}: GraphCanvasProps) {
  const fgRef = useRef<ForceGraphMethods<N, L> | undefined>(undefined);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 800, height: 600 });
  const [hoverId, setHoverId] = useState<string | null>(null);

  // Track container size
  useEffect(() => {
    if (!wrapRef.current) return;
    const ro = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    ro.observe(wrapRef.current);
    return () => ro.disconnect();
  }, []);

  // The library mutates the objects it gets, so hand it copies.
  const data = useMemo(() => {
    const pairCount = new Map<string, number>();
    const ls: L[] = links.map((l) => {
      const k = [l.source, l.target].sort().join("|");
      const i = pairCount.get(k) ?? 0;
      pairCount.set(k, i + 1);
      return { ...l, __curvature: i === 0 ? 0 : 0.25 * Math.ceil(i / 2) * (i % 2 ? 1 : -1) };
    });
    return { nodes: nodes.map((n) => ({ ...n, __deg: n.degree })) as N[], links: ls };
  }, [nodes, links]);

  const neighbours = useMemo(() => {
    const m = new Map<string, Set<string>>();
    for (const l of links) {
      if (!m.has(l.source)) m.set(l.source, new Set());
      if (!m.has(l.target)) m.set(l.target, new Set());
      m.get(l.source)!.add(l.target);
      m.get(l.target)!.add(l.source);
    }
    return m;
  }, [links]);

  // Gentle pull towards the centre. Without it, small disconnected islands (e.g. a document
  // whose entities link to nothing else) drift far away and "fit to view" shrinks the main
  // cluster into an unreadable blob.
  useEffect(() => {
    const fg = fgRef.current;
    if (!fg) return;
    let simNodes: N[] = [];
    const gravity = Object.assign(
      (alpha: number) => {
        for (const n of simNodes) {
          n.vx = (n.vx ?? 0) - (n.x ?? 0) * 0.05 * alpha;
          n.vy = (n.vy ?? 0) - (n.y ?? 0) * 0.05 * alpha;
        }
      },
      { initialize: (ns: N[]) => { simNodes = ns; } },
    );
    fg.d3Force("gravity", gravity);
  }, [data]);

  // Fit to screen once the layout has settled after the data changes
  const fitted = useRef(false);
  useEffect(() => {
    fitted.current = false;
    // rough fit early so the user isn't staring at a tiny cluster; refined in onEngineStop
    const t = setTimeout(() => {
      const fg = fgRef.current;
      if (fg && !fitted.current) fg.zoomToFit(300, 60);
    }, 1000);
    return () => clearTimeout(t);
  }, [data]);
  const fitView = () => {
    const fg = fgRef.current;
    if (!fg || fitted.current) return;
    fitted.current = true;
    fg.zoomToFit(400, 60);
    setTimeout(() => {
      if (fg.zoom() > 3) fg.zoom(3, 300); // don't blow tiny graphs up to huge circles
    }, 450);
  };

  // Centre on the selected node
  useEffect(() => {
    if (!selectedId) return;
    const n = data.nodes.find((x) => x.id === selectedId);
    if (n && n.x !== undefined && n.y !== undefined) {
      fgRef.current?.centerAt(n.x, n.y, 600);
      fgRef.current?.zoom(2.5, 600);
    }
  }, [selectedId, data]);

  const focus = hoverId ?? selectedId ?? null;
  const hasHighlight = !!highlightNodes && highlightNodes.size > 0;

  const isNodeLit = (id: string) => {
    if (hasHighlight) return highlightNodes!.has(id);
    if (!focus) return true;
    return id === focus || !!neighbours.get(focus)?.has(id);
  };
  const isLinkLit = (l: L) => {
    const s = idOf(l.source), t = idOf(l.target);
    if (hasHighlight) return !!highlightLinks?.has(linkKey(s, t)) || !!highlightLinks?.has(linkKey(t, s));
    if (!focus) return true;
    return s === focus || t === focus;
  };

  const color = (n: N) => (colorBy === "community" ? communityColor(n.community) : typeColor(n.type));
  const radius = (n: N) => 3 + Math.sqrt(n.__deg ?? 1) * 1.6;

  return (
    <div ref={wrapRef} className="absolute inset-0">
      <ForceGraph2D<N, L>
        ref={fgRef}
        width={size.width}
        height={size.height}
        graphData={data}
        backgroundColor="rgba(0,0,0,0)"
        cooldownTicks={120}
        cooldownTime={4000}
        onEngineStop={fitView}
        d3VelocityDecay={0.3}
        linkCurvature={(l) => l.__curvature}
        linkColor={(l) => (isLinkLit(l) ? (hasHighlight ? "rgba(250,204,21,0.85)" : "rgba(148,163,184,0.45)") : "rgba(71,85,105,0.12)")}
        linkWidth={(l) => (hasHighlight && isLinkLit(l) ? 2.5 : 1)}
        linkDirectionalArrowLength={3.5}
        linkDirectionalArrowRelPos={1}
        linkLabel={(l) => escapeHtml(l.relation)}
        linkCanvasObjectMode={() => "after"}
        linkCanvasObject={(l, ctx, scale) => {
          // Relation labels for highlighted / focused links when zoomed in
          if (!isLinkLit(l) || (!hasHighlight && !focus) || scale < 1.2) return;
          const s = l.source as N, t = l.target as N;
          if (s.x === undefined || t.x === undefined) return;
          const fontSize = 9 / scale;
          ctx.font = `${fontSize}px sans-serif`;
          ctx.fillStyle = "rgba(226,232,240,0.85)";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(l.relation.toLowerCase().replace(/_/g, " "), (s.x + t.x!) / 2, (s.y! + t.y!) / 2);
        }}
        // The tooltip is rendered as HTML and its text comes from uploaded documents (via the LLM),
        // so every value must be escaped or a document could inject a script.
        nodeLabel={(n) =>
          `<b>${escapeHtml(n.name)}</b> <span style="opacity:.7">(${escapeHtml(n.type)})</span><br/>${escapeHtml((n.description || "").slice(0, 220))}`
        }
        nodeCanvasObject={(n, ctx, scale) => {
          const lit = isNodeLit(n.id as string);
          const r = radius(n);
          ctx.globalAlpha = lit ? 1 : 0.12;
          ctx.beginPath();
          ctx.arc(n.x!, n.y!, r, 0, 2 * Math.PI);
          ctx.fillStyle = color(n);
          ctx.fill();
          if (n.id === selectedId || (hasHighlight && lit)) {
            ctx.lineWidth = 2 / scale;
            ctx.strokeStyle = "#fde047";
            ctx.stroke();
          }
          const showLabel = lit && (showAllLabels || data.nodes.length <= 40 || scale > 1.6 || n.__deg >= 6 || n.id === focus || hasHighlight);
          if (showLabel) {
            const fontSize = Math.max(11 / scale, 2.5);
            ctx.font = `${fontSize}px sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            ctx.fillStyle = "#e2e8f0";
            ctx.fillText(n.name, n.x!, n.y! + r + 1.5);
          }
          ctx.globalAlpha = 1;
        }}
        nodePointerAreaPaint={(n, paint, ctx) => {
          ctx.fillStyle = paint;
          ctx.beginPath();
          ctx.arc(n.x!, n.y!, radius(n) + 2, 0, 2 * Math.PI);
          ctx.fill();
        }}
        onNodeHover={(n) => setHoverId(n ? (n.id as string) : null)}
        onNodeClick={(n) => onNodeClick?.(n as EntitySummary)}
      />
    </div>
  );
}
