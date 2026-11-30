"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Boxes, Loader2, Route, X } from "lucide-react";
import Graph, { linkKey } from "@/components/Graph";
import EntityPanel from "@/components/EntityPanel";
import EntityPicker from "@/components/EntityPicker";
import {
  api, communityColor, TYPE_COLORS, typeColor,
  type Community, type EntitySummary, type GraphData, type PathResult, type Stats,
} from "@/lib/api";

export default function GraphPage() {
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Types the user switched OFF (empty = show everything)
  const [hiddenTypes, setHiddenTypes] = useState<string[]>([]);
  const types = useMemo(
    () => (hiddenTypes.length ? Object.keys(TYPE_COLORS).filter((t) => !hiddenTypes.includes(t)) : []),
    [hiddenTypes],
  );
  const [limit, setLimit] = useState(300);
  const [colorBy, setColorBy] = useState<"type" | "community">("type");
  const [community, setCommunity] = useState<number | undefined>(undefined);
  const [selected, setSelected] = useState<string | null>(null);

  const [from, setFrom] = useState<EntitySummary | null>(null);
  const [to, setTo] = useState<EntitySummary | null>(null);
  const [path, setPath] = useState<PathResult | null>(null);
  const [pathError, setPathError] = useState<string | null>(null);

  const [communities, setCommunities] = useState<Community[]>([]);
  const [commStatus, setCommStatus] = useState<Stats["community_status"] | null>(null);

  const loadGraph = useCallback(() => {
    api
      .graph({ limit, types, community })
      .then((g) => {
        setGraph(g);
        setError(null); // clear an earlier error once a load succeeds
      })
      .catch((e) => setError(e.message));
  }, [limit, types, community]);

  const loadCommunities = useCallback(() => {
    api
      .communities()
      .then((r) => {
        setCommunities(r.communities);
        setCommStatus(r.status);
      })
      .catch(() => {});
  }, []);

  useEffect(loadGraph, [loadGraph]);
  useEffect(loadCommunities, [loadCommunities]);

  // poll while communities are being built
  useEffect(() => {
    if (commStatus?.status !== "running") return;
    const t = setInterval(() => {
      api
        .communities()
        .then((r) => {
          setCommunities(r.communities);
          setCommStatus(r.status);
          if (r.status.status !== "running") {
            loadGraph();
            setColorBy("community");
          }
        })
        .catch((e) => setError(e.message)); // e.g. backend restarted mid-build
    }, 2000);
    return () => clearInterval(t);
  }, [commStatus?.status, loadGraph]);

  async function findPath() {
    if (!from || !to) return;
    setPathError(null);
    try {
      const r = await api.path(from.id, to.id);
      setPath(r);
      if (!r.paths.length) setPathError("These entities are not connected in the graph.");
      setSelected(null);
    } catch (e) {
      setPathError((e as Error).message);
    }
  }

  const highlight = useMemo(() => {
    const nodes = new Set<string>();
    const links = new Set<string>();
    path?.paths.forEach((p) => {
      p.nodes.forEach((n) => nodes.add(n.id));
      p.nodes.slice(1).forEach((n, i) => links.add(linkKey(p.nodes[i].id, n.id)));
    });
    return { nodes, links };
  }, [path]);

  // Nodes on a highlighted path must be part of the rendered graph even if filtered out
  const rendered = useMemo(() => {
    if (!graph) return null;
    if (!path) return graph;
    const ids = new Set(graph.nodes.map((n) => n.id));
    const extra = path.paths.flatMap((p) => p.nodes).filter((n) => !ids.has(n.id) && ids.add(n.id));
    const extraLinks = path.paths.flatMap((p) =>
      p.steps.flatMap((s) => s.relationships.map((r) => ({ source: r.source, target: r.target, relation: r.relation, weight: r.weight }))),
    );
    const linkIds = new Set(graph.links.map((l) => `${l.source}|${l.target}|${l.relation}`));
    return {
      ...graph,
      nodes: [...graph.nodes, ...extra],
      links: [...graph.links, ...extraLinks.filter((l) => !linkIds.has(`${l.source}|${l.target}|${l.relation}`))],
    };
  }, [graph, path]);

  // Clicking a chip hides/shows that type; the last visible type can't be hidden.
  const toggleType = (t: string) =>
    setHiddenTypes((hidden) => {
      if (hidden.includes(t)) return hidden.filter((x) => x !== t);
      const next = [...hidden, t];
      return next.length >= Object.keys(TYPE_COLORS).length ? hidden : next;
    });

  return (
    <div className="flex h-[calc(100vh-3.5rem)]">
      {/* ---------- left sidebar ---------- */}
      <aside className="w-80 shrink-0 space-y-6 overflow-y-auto border-r border-slate-800 bg-slate-950/60 p-4">
        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Find an entity</h3>
          <EntityPicker placeholder="Search people, orgs, concepts…" onSelect={(e) => { setSelected(e.id); setPath(null); }} />
        </section>

        <section className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Filter by type</h3>
          <div className="flex flex-wrap gap-1.5">
            {Object.keys(TYPE_COLORS).map((t) => {
              const on = !hiddenTypes.includes(t);
              return (
                <button
                  key={t}
                  onClick={() => toggleType(t)}
                  className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] transition ${
                    on ? "border-slate-600 text-slate-200" : "border-slate-800 text-slate-600"
                  }`}
                >
                  <span className="h-2 w-2 rounded-full" style={{ background: on ? typeColor(t) : "#334155" }} />
                  {t}
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-2 pt-1 text-xs text-slate-400">
            <span>Colour by</span>
            {(["type", "community"] as const).map((c) => (
              <button
                key={c}
                onClick={() => setColorBy(c)}
                className={`rounded px-2 py-0.5 ${colorBy === c ? "bg-indigo-500/20 text-indigo-300" : "hover:bg-slate-800"}`}
              >
                {c}
              </button>
            ))}
          </div>
          <label className="flex items-center gap-2 text-xs text-slate-400">
            Show top
            <select
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5"
            >
              {[100, 300, 600, 1500].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
            entities
          </label>
        </section>

        <section className="space-y-2">
          <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <Route className="h-3.5 w-3.5" /> How are they connected?
          </h3>
          <EntityPicker placeholder="From…" value={from} onSelect={setFrom} />
          <EntityPicker placeholder="To…" value={to} onSelect={setTo} />
          <div className="flex gap-2">
            <button
              disabled={!from || !to}
              onClick={findPath}
              className="flex-1 rounded-lg bg-indigo-500 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-400 disabled:opacity-40"
            >
              Find path
            </button>
            {path && (
              <button onClick={() => { setPath(null); setPathError(null); }} className="rounded-lg border border-slate-700 px-3 text-sm hover:bg-slate-800">
                Clear
              </button>
            )}
          </div>
          {pathError && <p className="text-xs text-amber-300">{pathError}</p>}
        </section>

        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <Boxes className="h-3.5 w-3.5" /> Communities
            </h3>
            <button
              disabled={commStatus?.status === "running"}
              onClick={() => api.buildCommunities().then(loadCommunities).catch((e) => setError(e.message))}
              className="flex items-center gap-1 rounded border border-slate-700 px-2 py-0.5 text-[11px] text-slate-300 hover:bg-slate-800 disabled:opacity-50"
            >
              {commStatus?.status === "running" && <Loader2 className="h-3 w-3 animate-spin" />}
              {communities.length ? "Rebuild" : "Build"}
            </button>
          </div>
          <p className="text-[11px] leading-relaxed text-slate-500">
            Clusters of tightly connected entities, each summarised by the LLM. Used by the &quot;Global&quot; question mode.
            {commStatus?.stale && communities.length > 0 && <span className="text-amber-400"> New documents were added since the last build.</span>}
          </p>
          {commStatus?.error && <p className="text-xs text-red-300">{commStatus.error}</p>}
          {community !== undefined && (
            <button onClick={() => setCommunity(undefined)} className="flex items-center gap-1 text-xs text-indigo-300">
              <X className="h-3 w-3" /> Show all communities
            </button>
          )}
          <ul className="space-y-1.5">
            {communities.map((c) => (
              <li key={c.id}>
                <button
                  onClick={() => { setCommunity(c.id); setColorBy("community"); setPath(null); }}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    community === c.id ? "border-indigo-500/60 bg-indigo-500/10" : "border-slate-800 hover:bg-slate-900"
                  }`}
                >
                  <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                    <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: communityColor(c.id) }} />
                    {c.title}
                    <span className="ml-auto text-slate-500">{c.size}</span>
                  </div>
                  {community === c.id && (
                    <div className="mt-2 space-y-1.5 text-[11px] leading-relaxed text-slate-400">
                      <p>{c.summary}</p>
                      <ul className="list-disc pl-4">{c.findings.map((f, i) => <li key={i}>{f}</li>)}</ul>
                    </div>
                  )}
                </button>
              </li>
            ))}
          </ul>
        </section>
      </aside>

      {/* ---------- graph ---------- */}
      <div className="relative min-w-0 flex-1">
        {error && <div className="absolute left-4 top-4 z-10 rounded bg-red-500/15 px-3 py-2 text-sm text-red-200">{error}</div>}
        {graph && graph.nodes.length === 0 && (
          <div className="absolute inset-0 grid place-items-center text-sm text-slate-500">
            The graph is empty. Upload documents on the Documents page first.
          </div>
        )}
        {rendered && rendered.nodes.length > 0 && (
          <Graph
            nodes={rendered.nodes}
            links={rendered.links}
            colorBy={colorBy}
            selectedId={selected}
            highlightNodes={highlight.nodes}
            highlightLinks={highlight.links}
            onNodeClick={(n) => setSelected(n.id)}
          />
        )}
        {graph && (
          <div className="pointer-events-none absolute bottom-3 left-3 rounded bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-400">
            showing {graph.nodes.length} of {graph.total_nodes} entities · {graph.links.length} relationships · click a node for details
          </div>
        )}

        {/* path result overlay */}
        {path && path.paths.length > 0 && (
          <div className="absolute right-3 top-3 z-10 max-h-[70%] w-96 overflow-y-auto rounded-xl border border-amber-400/30 bg-slate-950/95 p-4 text-sm shadow-2xl">
            <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-amber-300">Connection paths</h3>
            {path.paths.map((p, i) => (
              <div key={i} className="mb-4 last:mb-0">
                <div className="mb-1 text-[11px] text-slate-500">Path {i + 1} · {p.steps.length} hop{p.steps.length > 1 ? "s" : ""}</div>
                <ol className="space-y-1.5">
                  {p.steps.map((s, j) => (
                    <li key={j} className="rounded-lg bg-slate-900 p-2 text-xs">
                      <span className="font-medium text-slate-200">{s.from}</span>
                      <span className="mx-1.5 font-mono text-[10px] text-amber-200">
                        {s.relationships.map((r) => (r.source_name === s.from ? `—${r.relation}→` : `←${r.relation}—`)).join(" / ")}
                      </span>
                      <span className="font-medium text-slate-200">{s.to}</span>
                      {s.relationships[0]?.description && (
                        <p className="mt-1 text-slate-500">{s.relationships[0].description}</p>
                      )}
                    </li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ---------- right detail panel ---------- */}
      {selected && (
        <div className="w-[26rem] shrink-0">
          <EntityPanel key={selected} entityId={selected} onClose={() => setSelected(null)} onNavigate={setSelected} />
        </div>
      )}
    </div>
  );
}
