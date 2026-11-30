"use client";

import dynamic from "next/dynamic";

// The canvas graph touches `window`, so it is only rendered in the browser.
const Graph = dynamic(() => import("./GraphCanvas"), {
  ssr: false,
  loading: () => <div className="absolute inset-0 grid place-items-center text-slate-500 text-sm">Loading graph…</div>,
});

export default Graph;
export { linkKey } from "./linkKey";
