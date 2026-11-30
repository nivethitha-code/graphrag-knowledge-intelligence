"use client";

import { useEffect, useState } from "react";
import { ArrowRight, FileText, Loader2, X } from "lucide-react";
import { api, typeColor, type EntityDetail } from "@/lib/api";

export function TypeBadge({ type }: { type: string }) {
  return (
    <span
      className="rounded px-1.5 py-0.5 text-[10px] font-medium tracking-wide"
      style={{ background: `${typeColor(type)}22`, color: typeColor(type) }}
    >
      {type}
    </span>
  );
}

export default function EntityPanel({
  entityId,
  onClose,
  onNavigate,
}: {
  entityId: string;
  onClose: () => void;
  onNavigate: (id: string) => void;
}) {
  const [entity, setEntity] = useState<EntityDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  // The parent passes key={entityId}, so state starts fresh for every entity.
  useEffect(() => {
    api.entity(entityId).then(setEntity).catch((e) => setError(e.message));
  }, [entityId]);

  return (
    <aside className="flex h-full flex-col border-l border-slate-800 bg-slate-950/95">
      <div className="flex items-start gap-2 border-b border-slate-800 p-4">
        {entity ? (
          <div className="min-w-0">
            <h2 className="text-lg font-semibold text-slate-100 leading-tight">{entity.name}</h2>
            <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <TypeBadge type={entity.type} />
              <span>{entity.degree} connections</span>
              {entity.community !== null && <span>· community {entity.community}</span>}
            </div>
            {entity.aliases.length > 0 && (
              <div className="mt-1 text-xs text-slate-500">aka {entity.aliases.join(", ")}</div>
            )}
          </div>
        ) : (
          <div className="text-sm text-slate-500">{error ?? <Loader2 className="h-4 w-4 animate-spin" />}</div>
        )}
        <button onClick={onClose} className="ml-auto rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-slate-200">
          <X className="h-4 w-4" />
        </button>
      </div>

      {entity && (
        <div className="flex-1 space-y-6 overflow-y-auto p-4 text-sm">
          <section>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">What the documents say</h3>
            <ul className="space-y-1.5 text-slate-300">
              {entity.descriptions.length ? (
                entity.descriptions.map((d, i) => <li key={i} className="leading-relaxed">• {d}</li>)
              ) : (
                <li className="text-slate-500">No description extracted.</li>
              )}
            </ul>
          </section>

          <section>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Relationships ({entity.relationships.length})
            </h3>
            <ul className="space-y-2">
              {entity.relationships.map((r, i) => {
                const outgoing = r.source === entity.id;
                const other = outgoing ? r.target : r.source;
                const otherName = outgoing ? r.target_name : r.source_name;
                return (
                  <li key={i} className="rounded-lg border border-slate-800 bg-slate-900/50 p-2.5">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      {!outgoing && (
                        <button onClick={() => onNavigate(other)} className="font-medium text-indigo-300 hover:underline">
                          {otherName}
                        </button>
                      )}
                      {!outgoing && <ArrowRight className="h-3 w-3 text-slate-600" />}
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">{r.relation}</span>
                      {outgoing && <ArrowRight className="h-3 w-3 text-slate-600" />}
                      {outgoing && (
                        <button onClick={() => onNavigate(other)} className="font-medium text-indigo-300 hover:underline">
                          {otherName}
                        </button>
                      )}
                    </div>
                    {r.description && <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{r.description}</p>}
                  </li>
                );
              })}
            </ul>
          </section>

          <section>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Mentioned in</h3>
            <div className="mb-3 flex flex-wrap gap-1.5">
              {entity.documents.map((d) => (
                <span key={d.id} className="flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
                  <FileText className="h-3 w-3" /> {d.name}
                </span>
              ))}
            </div>
            <div className="space-y-2">
              {entity.mentions.map((m) => (
                <blockquote key={m.chunk_id} className="rounded-lg border-l-2 border-indigo-500/50 bg-slate-900/50 p-2.5 text-xs leading-relaxed text-slate-400">
                  <div className="mb-1 text-[10px] uppercase tracking-wide text-slate-600">{m.doc_name}</div>
                  {m.text.length > 450 ? m.text.slice(0, 450) + "…" : m.text}
                </blockquote>
              ))}
            </div>
          </section>
        </div>
      )}
    </aside>
  );
}
