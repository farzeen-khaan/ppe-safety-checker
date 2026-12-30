import { SafetyChecker } from "@/components/SafetyChecker";

// A server component: this text is rendered to HTML at build time. Only SafetyChecker runs in the browser.
export default function Page() {
  return (
    <main>
      <header>
        <h1>PPE Safety Checker</h1>
        <p>Checks every worker in a construction-site photo for a helmet and a high-visibility vest.</p>
        <div className="legend">
          <span><span className="dot dot-compliant" />Compliant</span>
          <span><span className="dot dot-violation" />Violation</span>
          <span><span className="dot dot-unchecked" />Not checked: smaller than 15% of the photo height</span>
        </div>
        <p className="notice">
          <strong>Demo.</strong> The photo itself is not stored. The result (counts, verdicts, photo name) is saved
          to a shared log, appears in History for everyone, and may send an alert to a Discord channel. Use site
          photos without personal details. The first request after a quiet spell can take 10–20 seconds while the
          server and database wake up. Limit: 10 photos per hour.
        </p>
      </header>

      <SafetyChecker />

      <footer>
        {/* /docs is FastAPI's page, not a Next.js route, so a plain link. */}
        API: <a href="/docs">/docs</a> · Detection model fine-tuned from Ultralytics YOLO26n · Summaries are
        automated: check them against the figures.
      </footer>
    </main>
  );
}
