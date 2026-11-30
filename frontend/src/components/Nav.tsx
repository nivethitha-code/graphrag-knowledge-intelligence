"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Database, MessageSquare, Network, Sparkles } from "lucide-react";
import { api, type Health } from "@/lib/api";

const LINKS = [
  { href: "/", label: "Documents", icon: Database },
  { href: "/graph", label: "Knowledge Graph", icon: Network },
  { href: "/chat", label: "Ask", icon: MessageSquare },
];

export default function Nav() {
  const pathname = usePathname();
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setOffline(true));
  }, []);

  return (
    <header className="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur sticky top-0 z-30">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center gap-6 px-4">
        <Link href="/" className="flex items-center gap-2 font-semibold text-slate-100">
          <Sparkles className="h-5 w-5 text-indigo-400" />
          <span className="hidden sm:inline">GraphRAG Intelligence</span>
        </Link>
        <nav className="flex gap-1">
          {LINKS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-sm transition ${
                  active ? "bg-indigo-500/15 text-indigo-300" : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className="hidden md:inline">{label}</span>
              </Link>
            );
          })}
        </nav>
        <div className="ml-auto text-xs">
          {offline ? (
            <span className="rounded-full bg-red-500/15 px-3 py-1 text-red-300">Backend offline</span>
          ) : health ? (
            health.llm_configured ? (
              <span className="rounded-full bg-emerald-500/10 px-3 py-1 text-emerald-300">
                {health.llm_provider} · {health.llm_model}
              </span>
            ) : (
              <span className="rounded-full bg-amber-500/15 px-3 py-1 text-amber-300">LLM not configured</span>
            )
          ) : null}
        </div>
      </div>
    </header>
  );
}
