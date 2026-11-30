"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { Globe2, Loader2, Network, Search, Send, SplitSquareHorizontal, Trash2 } from "lucide-react";
import Evidence from "@/components/Evidence";
import { api, type QueryMode, type QueryResponse } from "@/lib/api";

type Mode = QueryMode | "compare";

interface Message {
  role: "user" | "assistant";
  content: string;
  mode?: Mode;
  results?: QueryResponse[]; // 2 results when comparing
  failed?: { mode: QueryMode; error: string }[]; // compare: one side can fail while the other answers
  error?: string;
}

const MODES: { id: Mode; label: string; icon: typeof Network; hint: string }[] = [
  { id: "graph", label: "GraphRAG", icon: Network, hint: "Entities + relationships + multi-hop paths + source text. Best for connecting facts across documents." },
  { id: "vector", label: "Vector RAG", icon: Search, hint: "Classic RAG: the most similar chunks by cosine similarity. A baseline to compare against." },
  { id: "global", label: "Global", icon: Globe2, hint: "Answers from community summaries. Best for big-picture questions. Build communities on the Graph page first." },
  { id: "compare", label: "Compare", icon: SplitSquareHorizontal, hint: "Runs GraphRAG and Vector RAG side by side so you can see the difference." },
];

const SUGGESTIONS = [
  "How is Sofia Reyes connected to Northwind Ventures?",
  "Which people are linked to both Helix Biotech and the Global Health Innovation Summit?",
  "Why might Northwind Ventures benefit from the Lumen AI acquisition?",
  "What are the main themes across these documents?",
];

const MODE_LABEL: Record<QueryMode, string> = { graph: "GraphRAG", vector: "Vector RAG", global: "Global" };

function Answer({ result }: { result: QueryResponse }) {
  return (
    <>
      {result.note && <div className="mb-2 text-[11px] text-amber-300/80">{result.note}</div>}
      <div className="prose-answer text-sm text-slate-300">
        <ReactMarkdown>{result.answer}</ReactMarkdown>
      </div>
      <Evidence result={result} />
    </>
  );
}

export default function ChatPage() {
  const [mode, setMode] = useState<Mode>("graph");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), [messages, loading]);

  async function ask(raw: string) {
    const question = raw.trim();
    if (question.length < 2 || loading) return;
    // Only complete question -> answer pairs go into the history; a question whose answer
    // failed is dropped together with its error, so turns always alternate user/assistant.
    const history: { role: "user" | "assistant"; content: string }[] = [];
    messages.forEach((m, i) => {
      const reply = messages[i + 1];
      if (m.role === "user" && reply?.role === "assistant" && !reply.error) {
        history.push({ role: "user", content: m.content });
        history.push({ role: "assistant", content: reply.results?.[0]?.answer ?? "" });
      }
    });
    setMessages((ms) => [...ms, { role: "user", content: question }]);
    setInput("");
    setLoading(true);
    const modes: QueryMode[] = mode === "compare" ? ["graph", "vector"] : [mode];
    const settled = await Promise.allSettled(modes.map((m) => api.query(question, m, history)));
    const results: QueryResponse[] = [];
    const failed: { mode: QueryMode; error: string }[] = [];
    settled.forEach((s, i) =>
      s.status === "fulfilled" ? results.push(s.value) : failed.push({ mode: modes[i], error: (s.reason as Error).message }),
    );
    setMessages((ms) => [
      ...ms,
      results.length
        ? { role: "assistant", content: "", mode, results, failed }
        : { role: "assistant", content: "", mode, error: failed[0].error },
    ]);
    setLoading(false);
  }

  const activeMode = MODES.find((m) => m.id === mode)!;

  return (
    <div className="mx-auto flex h-[calc(100vh-3.5rem)] max-w-6xl flex-col px-4">
      <div className="flex-1 space-y-6 overflow-y-auto py-6">
        {messages.length === 0 && (
          <div className="mx-auto max-w-2xl pt-10 text-center">
            <h1 className="text-2xl font-semibold text-slate-100">Ask your knowledge graph</h1>
            <p className="mt-2 text-sm text-slate-400">
              GraphRAG finds the entities in your question, walks the relationships between them across all
              documents, and answers using both the graph and the original text.
            </p>
            <div className="mt-8 grid gap-2 sm:grid-cols-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => ask(s)}
                  className="rounded-xl border border-slate-800 bg-slate-900/40 p-3 text-left text-sm text-slate-300 hover:border-indigo-500/50 hover:bg-slate-900"
                >
                  {s}
                </button>
              ))}
            </div>
            <p className="mt-3 text-[11px] text-slate-600">The suggestions match the sample documents on the Documents page.</p>
          </div>
        )}

        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="flex justify-end">
              <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-indigo-500/20 px-4 py-2.5 text-sm text-slate-100">{m.content}</div>
            </div>
          ) : (
            <div key={i}>
              {m.error ? (
                <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">{m.error}</div>
              ) : (
                <div className={`grid gap-4 ${m.results!.length + (m.failed?.length ?? 0) > 1 ? "md:grid-cols-2" : ""}`}>
                  {m.results!.map((r, j) => (
                    <div key={j} className="min-w-0 rounded-2xl border border-slate-800 bg-slate-900/40 p-4">
                      <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-indigo-300/80">{MODE_LABEL[r.mode]}</div>
                      <Answer result={r} />
                    </div>
                  ))}
                  {m.failed?.map((f) => (
                    <div key={f.mode} className="min-w-0 rounded-2xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-200">
                      <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-red-300/80">{MODE_LABEL[f.mode]}</div>
                      {f.error}
                    </div>
                  ))}
                </div>
              )}
            </div>
          ),
        )}

        {loading && (
          <div className="flex items-center gap-2 text-sm text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin" />
            {mode === "graph" || mode === "compare" ? "Finding entities, walking the graph, reading sources…" : "Thinking…"}
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="border-t border-slate-800 py-4">
        <div className="mb-2 flex flex-wrap items-center gap-1.5">
          {MODES.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setMode(id)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs transition ${
                mode === id ? "bg-indigo-500/20 text-indigo-200" : "text-slate-400 hover:bg-slate-800"
              }`}
            >
              <Icon className="h-3.5 w-3.5" /> {label}
            </button>
          ))}
          {messages.length > 0 && (
            <button
              onClick={() => setMessages([])}
              className="ml-auto flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-slate-500 hover:bg-slate-800 hover:text-slate-300"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear chat
            </button>
          )}
        </div>
        <p className="mb-2 text-[11px] text-slate-500">{activeMode.hint}</p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
          className="flex gap-2"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question that connects people, organizations and events…"
            maxLength={2000}
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm outline-none focus:border-indigo-500"
          />
          <button
            aria-label="Send question"
            title="Send question"
            disabled={loading || input.trim().length < 2}
            className="rounded-xl bg-indigo-500 px-4 text-white hover:bg-indigo-400 disabled:opacity-40"
          >
            <Send className="h-4 w-4" />
          </button>
        </form>
      </div>
    </div>
  );
}
