"use client";

import { useMemo, useState } from "react";
import Graph from "@/components/Graph";
import { TypeBadge } from "@/components/EntityPanel";
import type { QueryResponse } from "@/lib/api";

type Tab = "paths" | "graph" | "sources" | "relationships" | "communities";

// Shows *why* the system answered the way it did: the retrieved sub-graph, paths and source chunks.
export default function Evidence({ result }: { result: QueryResponse }) {
  const tabs = useMemo(() => {
    const t: { id: Tab; label: string; count: number }[] = [];
    if (result.paths.length) t.push({ id: "paths", label: "Reasoning paths", count: result.paths.length });
    if (result.entities.length) t.push({ id: "graph", label: "Sub-graph", count: result.entities.length });
    if (result.sources.length) t.push({ id: "sources", label: "Sources", count: result.sources.length });
    if (result.relationships.length) t.push({ id: "relationships", label: "Relationships", count: result.relationships.length });
    if (result.communities.length) t.push({ id: "communities", label: "Communities", count: result.communities.length });
    return t;
  }, [result]);
  const [tab, setTab] = useState<Tab | null>(null);

  const sub = useMemo(() => {
    const ids = new Set(result.entities.map((e) => e.id));
    return {
      nodes: result.entities,
      links: result.relationships
        .filter((r) => ids.has(r.source) && ids.has(r.target))
        .map((r) => ({ source: r.source, target: r.target, relation: r.relation, weight: r.weight })),
    };
  }, [result]);

  if (!tabs.length) return null;

  return (
    <div className="mt-3">
      <div className="flex flex-wrap gap-1.5">
        {tabs.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(tab === t.id ? null : t.id)}
            className={`rounded-full border px-2.5 py-0.5 text-[11px] transition ${
              tab === t.id ? "border-indigo-500/60 bg-indigo-500/15 text-indigo-200" : "border-slate-700 text-slate-400 hover:bg-slate-800"
            }`}
          >
            {t.label} <span className="text-slate-500">{t.count}</span>
          </button>
        ))}
      </div>

      {tab === "paths" && (
        <ul className="mt-2 space-y-1.5">
          {result.paths.map((p, i) => (
            <li key={i} className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-900/70 p-2 text-xs">
              {p.map((n, j) => (
                <span key={j} className="flex items-center gap-1">
                  {j > 0 && <span className="text-amber-300/70">→</span>}
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">{n}</span>
                </span>
              ))}
            </li>
          ))}
        </ul>
      )}

      {tab === "graph" && (
        <div className="relative mt-2 h-80 overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
          <Graph nodes={sub.nodes} links={sub.links} showAllLabels />
        </div>
      )}

      {tab === "sources" && (
        <ul className="mt-2 space-y-2">
          {result.sources.map((s) => (
            <li key={s.id} className="rounded-lg border-l-2 border-indigo-500/60 bg-slate-900/70 p-2.5 text-xs">
              <div className="mb-1 flex items-center gap-2 text-[10px] uppercase tracking-wide text-slate-500">
                <b className="text-indigo-300">[{s.id}]</b> {s.doc_name}
                <span className="ml-auto normal-case">similarity {s.similarity.toFixed(2)}</span>
              </div>
              <p className="whitespace-pre-line leading-relaxed text-slate-400">{s.text}</p>
            </li>
          ))}
        </ul>
      )}

      {tab === "relationships" && (
        <ul className="mt-2 space-y-1">
          {result.relationships.map((r, i) => (
            <li key={i} className="rounded bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-400">
              <span className="text-slate-200">{r.source_name}</span>{" "}
              <span className="font-mono text-[10px] text-amber-200">{r.relation}</span>{" "}
              <span className="text-slate-200">{r.target_name}</span>
              {r.description && <span className="text-slate-500"> — {r.description}</span>}
            </li>
          ))}
        </ul>
      )}

      {tab === "communities" && (
        <ul className="mt-2 space-y-1.5">
          {result.communities.map((c) => (
            <li key={c.id} className="rounded-lg bg-slate-900/70 p-2.5 text-xs">
              <div className="font-medium text-slate-200">[C{c.id}] {c.title}</div>
              {c.summary && <p className="mt-1 text-slate-400">{c.summary}</p>}
            </li>
          ))}
        </ul>
      )}

      {tab === "graph" && result.entities.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {result.entities.slice(0, 12).map((e) => (
            <span key={e.id} className="flex items-center gap-1.5 rounded bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300">
              {e.name} <TypeBadge type={e.type} />
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
