"use client";

// Asks for the backend's access key when it requires one (APP_ACCESS_KEY is set) and the
// browser doesn't have a working key yet. The key is stored only in this browser.

import { useEffect, useState } from "react";
import { KeyRound, Loader2 } from "lucide-react";
import { API_URL, UNAUTHORIZED_EVENT, getAccessKey, setAccessKey } from "@/lib/api";

export default function AccessGate() {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    const show = () => setOpen(true);
    window.addEventListener(UNAUTHORIZED_EVENT, show);
    fetch(`${API_URL}/api/health`)
      .then((r) => r.json())
      .then((h) => {
        if (h.auth_required && !getAccessKey()) setOpen(true);
      })
      .catch(() => {}); // offline is shown by the nav bar
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, show);
  }, []);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const key = value.trim();
    if (!key) return;
    setChecking(true);
    setError(null);
    try {
      const r = await fetch(`${API_URL}/api/stats`, { headers: { "X-Access-Key": key } });
      if (r.status === 401) {
        setError("That key is not correct.");
        return;
      }
      setAccessKey(key);
      window.location.reload(); // reload so every page fetches its data with the key
    } catch {
      setError(`Cannot reach the backend at ${API_URL}.`);
    } finally {
      setChecking(false);
    }
  }

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur">
      <form onSubmit={submit} className="w-full max-w-sm space-y-4 rounded-2xl border border-slate-800 bg-slate-900 p-6">
        <div className="flex items-center gap-2 text-slate-100">
          <KeyRound className="h-5 w-5 text-indigo-400" />
          <h2 className="font-semibold">Access key required</h2>
        </div>
        <p className="text-sm text-slate-400">
          This GraphRAG instance is private. Enter the access key you set as <code>APP_ACCESS_KEY</code> on the backend.
          It is saved only in this browser.
        </p>
        <input
          type="password"
          autoFocus
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="Access key"
          autoComplete="current-password"
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm outline-none focus:border-indigo-500"
        />
        {error && <p className="text-sm text-red-300">{error}</p>}
        <button
          disabled={checking || !value.trim()}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-400 disabled:opacity-50"
        >
          {checking && <Loader2 className="h-4 w-4 animate-spin" />} Unlock
        </button>
      </form>
    </div>
  );
}
