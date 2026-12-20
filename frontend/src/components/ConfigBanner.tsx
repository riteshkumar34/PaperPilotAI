"use client";

import { AlertTriangle, KeyRound, X } from "lucide-react";
import { useState } from "react";
import type { HealthStatus } from "@/lib/types";

interface ConfigBannerProps {
  health: HealthStatus | null;
  backendError: string | null;
}

export function ConfigBanner({ health, backendError }: ConfigBannerProps) {
  const [dismissed, setDismissed] = useState(false);

  if (dismissed) return null;

  if (backendError) {
    return (
      <div className="mb-4 flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
        <div className="flex-1">
          <p className="font-semibold">Backend API unreachable</p>
          <p className="mt-0.5 text-rose-800">
            {backendError}. Make sure FastAPI is running on{" "}
            <code className="rounded bg-rose-100 px-1.5 py-0.5 font-mono text-xs">
              http://127.0.0.1:8000
            </code>
            .
          </p>
        </div>
        <button
          onClick={() => setDismissed(true)}
          className="rounded p-1 text-rose-500 hover:bg-rose-100"
          aria-label="Dismiss"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    );
  }

  if (health && !health.api_key_configured) {
    return (
      <div className="mb-4 flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950">
        <KeyRound className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
        <div className="flex-1">
          <p className="font-semibold">
            API key required for provider{" "}
            <span className="font-mono uppercase">{health.provider}</span>
          </p>
          <p className="mt-0.5 text-amber-900/90">
            Library PDF uploads, hybrid BM25 search, and arXiv discovery work now.
            To run live multi-agent synthesis, copy{" "}
            <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-xs">
              .env.example
            </code>{" "}
            to{" "}
            <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-xs">
              .env
            </code>
            , set{" "}
            <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-xs">
              LLM_API_KEY
            </code>
            , and restart the backend.
          </p>
        </div>
        <button
          onClick={() => setDismissed(true)}
          className="rounded p-1 text-amber-600 hover:bg-amber-100"
          aria-label="Dismiss"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    );
  }

  return null;
}
