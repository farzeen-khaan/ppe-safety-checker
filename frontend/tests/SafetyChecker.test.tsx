import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SafetyChecker } from "@/components/SafetyChecker";
import { analysis, detail, historyItem, summary } from "./fixtures";

// jsdom has no canvas or image decoding, so the resize step is replaced; everything else is real.
vi.mock("@/utils/resizePhoto", () => ({ resizePhoto: async (file: File) => file }));

type Reply = { status?: number; body: unknown } | Promise<{ status?: number; body: unknown }>;

/** Replaces fetch with fixed replies, and records the calls. */
function mockApi(replies: Record<string, () => Reply>) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", async (path: string, options?: RequestInit) => {
    const key = `${options?.method ?? "GET"} ${path}`;
    calls.push(key);
    const reply = replies[key];
    if (!reply) throw new Error(`Unexpected request: ${key}`);
    const { status = 200, body } = await reply();
    return new Response(JSON.stringify(body), { status });
  });
  return calls;
}

const HISTORY = "GET /api/history?limit=50";
const ANALYZE = "POST /api/analyze";
const SUMMARY = "POST /api/analyses/7/summary";
const DETAIL = "GET /api/analyses/7";

async function analysePhoto() {
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText(/choose a jpg/i), new File(["x"], "site.jpg", { type: "image/jpeg" }));
  await user.click(screen.getByRole("button", { name: "Analyse" }));
}

beforeEach(() => {
  URL.createObjectURL = () => "blob:photo";
  URL.revokeObjectURL = () => {};
  Element.prototype.scrollIntoView = () => {};
});
afterEach(() => vi.unstubAllGlobals());

test("Analyse is disabled until a photo is chosen", async () => {
  mockApi({ [HISTORY]: () => ({ body: [] }) });
  render(<SafetyChecker />);
  expect(screen.getByRole("button", { name: "Analyse" })).toBeDisabled();
  expect(await screen.findByText("No analyses yet.")).toBeInTheDocument();
});

test("verdicts show while the summary is still being written, then History reloads", async () => {
  let finishSummary: (reply: { body: unknown }) => void = () => {};
  const calls = mockApi({
    [HISTORY]: () => ({ body: [] }),
    [ANALYZE]: () => ({ status: 201, body: analysis }),
    [SUMMARY]: () => new Promise((resolve) => (finishSummary = resolve)),
  });
  render(<SafetyChecker />);
  await analysePhoto();

  expect(await screen.findByText("Missing helmet")).toBeInTheDocument();
  expect(screen.getByText("Severity: High")).toBeInTheDocument();
  expect(screen.getByRole("status")).toHaveTextContent("Saved as analysis #7 in 0.6 s. A Discord alert was sent. Writing");
  expect(screen.queryByText(summary.summary)).not.toBeInTheDocument();

  finishSummary({ body: summary });
  expect(await screen.findByText(summary.summary)).toBeInTheDocument();
  await waitFor(() => expect(calls.filter((call) => call === HISTORY)).toHaveLength(2));
  expect(screen.getByRole("button", { name: "Analyse" })).toBeEnabled();
});

test("a rate-limit error is shown and the form can be used again", async () => {
  mockApi({
    [HISTORY]: () => ({ body: [] }),
    [ANALYZE]: () => ({ status: 429, body: { detail: "Too many requests from your connection." } }),
  });
  render(<SafetyChecker />);
  await analysePhoto();
  await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Too many requests"));
  expect(screen.getByRole("button", { name: "Analyse" })).toBeEnabled();
});

test("if only the summary fails, the verdicts stay on screen", async () => {
  mockApi({
    [HISTORY]: () => ({ body: [] }),
    [ANALYZE]: () => ({ status: 201, body: analysis }),
    [SUMMARY]: () => ({ status: 503, body: { detail: "The incident log is waking up." } }),
  });
  render(<SafetyChecker />);
  await analysePhoto();
  expect(await screen.findByText("The incident log is waking up.")).toBeInTheDocument();
  expect(screen.getByText("Missing helmet")).toBeInTheDocument();
});

test("a History row opens its saved details with the keyboard", async () => {
  mockApi({ [HISTORY]: () => ({ body: [historyItem] }), [DETAIL]: () => ({ body: detail }) });
  render(<SafetyChecker />);
  const row = (await screen.findByText("site.jpg")).closest("tr")!;
  expect(within(row).getByText("High")).toBeInTheDocument();
  row.focus();
  await userEvent.keyboard("{Enter}");
  expect(await screen.findByText("Saved summary text.")).toBeInTheDocument();
});

test("History explains itself when the database is unreachable", async () => {
  mockApi({ [HISTORY]: () => ({ status: 503, body: { detail: "The incident log is waking up." } }) });
  render(<SafetyChecker />);
  expect(await screen.findByText("The incident log is waking up.")).toBeInTheDocument();
});
