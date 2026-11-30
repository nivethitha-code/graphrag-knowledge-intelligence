"use client";

import { useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import { api, typeColor, type EntitySummary } from "@/lib/api";

// Text box with entity autocomplete (name match + semantic match from the backend).
export default function EntityPicker({
  placeholder,
  value,
  onSelect,
}: {
  placeholder: string;
  value?: EntitySummary | null;
  onSelect: (e: EntitySummary) => void;
}) {
  const [q, setQ] = useState(value?.name ?? "");
  const [results, setResults] = useState<EntitySummary[]>([]);
  const [open, setOpen] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);

  // Keep the text in sync when the selected value changes from outside
  const [prevValue, setPrevValue] = useState(value);
  if (value !== prevValue) {
    setPrevValue(value);
    setQ(value?.name ?? "");
  }

  const searchable = open && q.trim().length >= 2;
  useEffect(() => {
    if (!searchable) return;
    const t = setTimeout(() => api.searchEntities(q.trim(), 8).then(setResults).catch(() => {}), 200);
    return () => clearTimeout(t);
  }, [q, searchable]);
  const visible = searchable ? results : [];

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  return (
    <div ref={boxRef} className="relative">
      <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-slate-500" />
      <input
        value={q}
        onChange={(e) => {
          setQ(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        placeholder={placeholder}
        className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-8 pr-3 text-sm outline-none focus:border-indigo-500"
      />
      {visible.length > 0 && (
        <ul className="absolute z-20 mt-1 max-h-72 w-full overflow-auto rounded-lg border border-slate-700 bg-slate-900 shadow-xl">
          {visible.map((r) => (
            <li key={r.id}>
              <button
                onClick={() => {
                  onSelect(r);
                  setQ(r.name);
                  setOpen(false);
                }}
                className="flex w-full items-center gap-2 px-3 py-2 text-left text-sm hover:bg-slate-800"
              >
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: typeColor(r.type) }} />
                <span className="truncate text-slate-200">{r.name}</span>
                <span className="ml-auto text-[10px] text-slate-500">{r.type}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
