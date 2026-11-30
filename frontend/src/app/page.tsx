"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, BookOpen, FileText, Loader2, RotateCw, Trash2, Upload } from "lucide-react";
import { api, typeColor, type Doc, type Health, type Stats } from "@/lib/api";

const STATUS_STYLE: Record<string, string> = {
  ready: "bg-emerald-500/10 text-emerald-300",
  processing: "bg-indigo-500/15 text-indigo-300",
  queued: "bg-slate-700/50 text-slate-300",
  deleting: "bg-slate-700/50 text-slate-400",
  failed: "bg-red-500/15 text-red-300",
};

function StatCard({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
      <div className="text-2xl font-semibold text-slate-100">{value}</div>
      <div className="text-xs uppercase tracking-wide text-slate-500 mt-1">{label}</div>
    </div>
  );
}

export default function DocumentsPage() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [showPaste, setShowPaste] = useState(false);
  const [pasteTitle, setPasteTitle] = useState("");
  const [pasteText, setPasteText] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [d, s] = await Promise.all([api.documents(), api.stats()]);
      setDocs(d);
      setStats(s);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    Promise.all([api.documents(), api.stats()])
      .then(([d, s]) => {
        setDocs(d);
        setStats(s);
      })
      .catch((e) => setError(e.message));
  }, []);

  // Poll while anything is being processed
  const active = docs.some((d) => ["queued", "processing", "deleting"].includes(d.status));
  useEffect(() => {
    if (!active) return;
    const t = setInterval(refresh, 1500);
    return () => clearInterval(t);
  }, [active, refresh]);

  async function run(fn: () => Promise<unknown>) {
    setBusy(true);
    setError(null);
    try {
      await fn();
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const upload = (files: FileList | File[] | null) => {
    if (!files || !files.length) return;
    run(async () => {
      const res = await api.upload(Array.from(files));
      if (res.errors.length) setError(res.errors.map((e) => e.error).join("\n"));
    });
  };

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 space-y-8">
      <section>
        <h1 className="text-2xl font-semibold text-slate-100">Knowledge base</h1>
        <p className="text-slate-400 mt-1 text-sm max-w-3xl">
          Upload documents. Each one is split into chunks and embedded for vector search. An LLM then reads every
          chunk and pulls out <b className="text-slate-300">entities</b> (people, organizations, places, events,
          concepts) and the <b className="text-slate-300">relationships</b> between them, which become one shared
          knowledge graph across all documents.
        </p>
      </section>

      {health && !health.llm_configured && (
        <div className="flex gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
          <AlertTriangle className="h-5 w-5 shrink-0" />
          <div>
            <b>No LLM configured yet.</b> Copy <code>backend/.env.example</code> to <code>backend/.env</code>, fill in
            your provider, model and API key, then restart the backend. Uploads need an LLM to extract the graph.
          </div>
        </div>
      )}

      {stats && (
        <section className="grid grid-cols-2 md:grid-cols-5 gap-3">
          <StatCard label="Documents" value={stats.documents} />
          <StatCard label="Chunks" value={stats.chunks} />
          <StatCard label="Entities" value={stats.entities} />
          <StatCard label="Relationships" value={stats.relationships} />
          <StatCard label="Communities" value={stats.communities} />
        </section>
      )}

      {stats && Object.keys(stats.entity_types).length > 0 && (
        <div className="flex flex-wrap gap-2">
          {Object.entries(stats.entity_types).map(([t, n]) => (
            <span key={t} className="flex items-center gap-2 rounded-full bg-slate-900 border border-slate-800 px-3 py-1 text-xs">
              <span className="h-2 w-2 rounded-full" style={{ background: typeColor(t) }} />
              {t} <span className="text-slate-500">{n}</span>
            </span>
          ))}
        </div>
      )}

      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          upload(e.dataTransfer.files);
        }}
        className={`rounded-xl border-2 border-dashed p-8 text-center transition ${
          dragging ? "border-indigo-400 bg-indigo-500/5" : "border-slate-800 bg-slate-900/30"
        }`}
      >
        <Upload className="mx-auto h-8 w-8 text-slate-500" />
        <p className="mt-2 text-slate-300">Drag & drop .txt, .md or .pdf files here</p>
        <p className="mt-1 text-xs text-slate-500">Up to 10 MB each · PDFs need a text layer (scanned PDFs need OCR first)</p>
        <div className="mt-4 flex flex-wrap justify-center gap-2">
          <button
            disabled={busy}
            onClick={() => fileInput.current?.click()}
            className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-400 disabled:opacity-50"
          >
            Choose files
          </button>
          <button
            disabled={busy}
            onClick={() => setShowPaste((v) => !v)}
            className="rounded-lg border border-slate-700 px-4 py-2 text-sm text-slate-200 hover:bg-slate-800"
          >
            Paste text
          </button>
          <button
            disabled={busy}
            onClick={() => run(api.loadSamples)}
            className="flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2 text-sm text-slate-200 hover:bg-slate-800"
          >
            <BookOpen className="h-4 w-4" /> Load sample documents
          </button>
        </div>
        <input
          ref={fileInput}
          type="file"
          multiple
          accept=".txt,.md,.pdf"
          className="hidden"
          onChange={(e) => {
            upload(e.target.files);
            e.target.value = "";
          }}
        />
        {showPaste && (
          <div className="mt-6 space-y-2 text-left max-w-3xl mx-auto">
            <input
              value={pasteTitle}
              onChange={(e) => setPasteTitle(e.target.value)}
              placeholder="Title (e.g. company-news)"
              maxLength={200}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            />
            <textarea
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              placeholder="Paste an article, report, notes…"
              rows={8}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm outline-none focus:border-indigo-500"
            />
            <button
              disabled={busy || !pasteTitle.trim() || pasteText.trim().length < 20}
              onClick={() =>
                run(async () => {
                  await api.addText(pasteTitle.trim(), pasteText);
                  setPasteText("");
                  setPasteTitle("");
                  setShowPaste(false);
                })
              }
              className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-400 disabled:opacity-50"
            >
              Add document
            </button>
          </div>
        )}
      </section>

      {error && (
        <div className="whitespace-pre-line rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">{error}</div>
      )}

      <section className="rounded-xl border border-slate-800 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-slate-900/80 text-slate-400 text-xs uppercase tracking-wide">
            <tr>
              <th className="text-left px-4 py-3">Document</th>
              <th className="text-left px-4 py-3">Status</th>
              <th className="text-right px-4 py-3 hidden md:table-cell">Chunks</th>
              <th className="text-right px-4 py-3 hidden md:table-cell">Entities</th>
              <th className="text-right px-4 py-3 hidden md:table-cell">Relations</th>
              <th className="px-4 py-3" />
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80">
            {docs.length === 0 && stats && (
              <tr>
                <td colSpan={6} className="px-4 py-10 text-center text-slate-500">
                  No documents yet. Try <b>Load sample documents</b> to see the system work end to end.
                </td>
              </tr>
            )}
            {docs.map((d) => (
              <tr key={d.id} className="hover:bg-slate-900/40">
                <td className="px-4 py-3">
                  <div className="flex items-center gap-2 text-slate-200">
                    <FileText className="h-4 w-4 text-slate-500" />
                    {d.filename}
                  </div>
                  {d.error && !["queued", "processing"].includes(d.status) && <div className="text-xs text-red-300 mt-1">{d.error}</div>}
                </td>
                <td className="px-4 py-3">
                  <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs ${STATUS_STYLE[d.status]}`}>
                    {(d.status === "processing" || d.status === "deleting") && <Loader2 className="h-3 w-3 animate-spin" />}
                    {d.status}
                    {d.status === "processing" && ` ${Math.round(d.progress * 100)}%`}
                  </span>
                  {d.status === "processing" && (
                    <div className="mt-2 h-1 w-32 rounded bg-slate-800">
                      <div className="h-1 rounded bg-indigo-400 transition-all" style={{ width: `${d.progress * 100}%` }} />
                    </div>
                  )}
                </td>
                <td className="px-4 py-3 text-right text-slate-400 hidden md:table-cell">{d.chunks}</td>
                <td className="px-4 py-3 text-right text-slate-400 hidden md:table-cell">{d.entities}</td>
                <td className="px-4 py-3 text-right text-slate-400 hidden md:table-cell">{d.relationships}</td>
                <td className="px-4 py-3 text-right whitespace-nowrap">
                  {(d.status === "failed" || (d.status === "ready" && d.error)) && (
                    <button
                      title="Retry - re-extracts only the chunks that failed"
                      disabled={busy}
                      onClick={() => run(() => api.retryDocument(d.id))}
                      className="rounded p-1.5 text-slate-500 hover:bg-indigo-500/10 hover:text-indigo-300 disabled:opacity-30"
                    >
                      <RotateCw className="h-4 w-4" />
                    </button>
                  )}
                  <button
                    title="Delete document"
                    disabled={d.status === "processing" || d.status === "deleting"}
                    onClick={() => run(() => api.deleteDocument(d.id))}
                    className="rounded p-1.5 text-slate-500 hover:bg-red-500/10 hover:text-red-300 disabled:opacity-30"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
