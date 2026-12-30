import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

// Production: a static export, served by FastAPI from ../web, so the page and the API share one origin.
// Development: `next dev` on :3000, with /api and /docs passed to the local FastAPI server on :8000.
export default function config(phase: string): NextConfig {
  if (phase !== PHASE_DEVELOPMENT_SERVER) return { output: "export" };
  const api = process.env.API_URL ?? "http://127.0.0.1:8000";
  return {
    // Two features that each make `next dev` write an AGENTS.md into the repository.
    agentRules: false,
    experimental: { agentUpgrade: false },
    rewrites: async () =>
      ["/api/:path*", "/docs", "/openapi.json"].map((source) => ({ source, destination: `${api}${source}` })),
  };
}
