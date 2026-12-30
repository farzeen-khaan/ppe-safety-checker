import { alertLabel, countsText, pakistanTime, shortName, verdictText } from "@/utils/format";

test("short names are unchanged; long names keep the start, the end and the extension", () => {
  expect(shortName("site.jpg")).toBe("site.jpg");
  const short = shortName("a-very-long-construction-site-photo-name-0042.jpg");
  expect(short).toHaveLength(28);
  expect(short).toMatch(/^a-very-long.*….*0042\.jpg$/);
});

test("times are shown in Pakistan time", () => {
  expect(pakistanTime("2026-11-25T13:00:00Z")).toContain("18:00");
  expect(pakistanTime("2026-11-25T20:30:00Z")).toMatch(/^26 Nov/); // past midnight in Karachi
});

test("counts, verdicts and alerts read as plain language", () => {
  expect(countsText({ people: 1, compliant: 1, in_violation: 0, too_far: 0 })).toMatch(/^1 person:/);
  expect(countsText({ people: 0, compliant: 0, in_violation: 0, too_far: 0 })).toMatch(/clearer photo/);
  expect(verdictText("too far to judge")).toBe("Not checked (too far)");
  expect(verdictText("missing helmet")).toBe("Missing helmet");
  expect(alertLabel("not_needed")).toBe("not needed");
});
