import { describe, expect, test } from "vitest";

import { sourceDate, sourceTitle } from "./sourceDisplay";

describe("sourceTitle", () => {
  test("prefers the metadata title over the stored identifier", () => {
    expect(
      sourceTitle({ source_id: "id-1", name: "UK1FYKOh-zs", file_name: "UK1FYKOh-zs.txt", metadata: { title: " Why ERP fails " } }),
    ).toBe("Why ERP fails");
  });

  test("falls back to name, file name, id and the given fallback", () => {
    expect(sourceTitle({ source_id: "id-1", name: "n", file_name: "f", metadata: {} })).toBe("n");
    expect(sourceTitle({ source_id: "id-1", file_name: "f", metadata: {} })).toBe("f");
    expect(sourceTitle({ source_id: "id-1", metadata: {} })).toBe("id-1");
    expect(sourceTitle({ metadata: {} }, "Markdown source")).toBe("Markdown source");
  });
});

describe("sourceDate", () => {
  test("uses the publication date as a local calendar date", () => {
    const text = sourceDate({ metadata: { date: "2026-03-06" }, created_at: "2026-12-11T01:00:00Z" });
    expect(text).toBe(new Date(2026, 2, 6).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" }));
  });

  test("falls back to the import timestamp without a metadata date", () => {
    const text = sourceDate({ metadata: {}, created_at: "2026-12-11T12:00:00Z" });
    expect(text).toBe(new Date("2026-12-11T12:00:00Z").toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" }));
  });

  test("ignores a malformed metadata date", () => {
    const text = sourceDate({ metadata: { date: "sometime" }, created_at: "2026-12-11T12:00:00Z" });
    expect(text).toContain("2026");
  });
});
