import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";

import ExploreView from "./ExploreView";

type FetchCall = { url: string };

const SOURCES = [
  {
    source_id: "s-1",
    name: "UK1FYKOh-zs",
    file_name: "UK1FYKOh-zs.txt",
    metadata: {
      kind: "youtube",
      source: "The ERP Perspective",
      title: "Why ERP projects fail",
      date: "2026-03-06",
    },
    created_at: "2026-12-11T12:00:00Z",
    insight_count: 0,
  },
];

function installFetch() {
  const calls: FetchCall[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string) => {
      const url = String(input);
      calls.push({ url });
      if (url.startsWith("/api/sources/facets")) {
        const youtubeOnly = url.includes("metadata=kind%3Ayoutube");
        const reportOnly = url.includes("metadata=kind%3Areport");
        const sourceFacet = youtubeOnly
          ? [{ value: "The ERP Perspective", count: 3 }]
          : reportOnly
            ? [{ value: "Gartner", count: 2 }]
            : [
                { value: "Gartner", count: 2 },
                { value: "The ERP Perspective", count: 3 },
              ];
        return new Response(
          JSON.stringify({
            facets: {
              kind: [
                { value: "report", count: 2 },
                { value: "youtube", count: 3 },
              ],
              source: sourceFacet,
              domain: [{ value: "technical", count: 5 }],
            },
          }),
          { status: 200 },
        );
      }
      if (url.startsWith("/api/sources")) {
        return new Response(
          JSON.stringify({ sources: SOURCES, total: 1, limit: 20, offset: 0 }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 200 });
    }),
  );
  return calls;
}

function renderExplore() {
  return render(
    <ExploreView
      onView={() => {}}
      onNavigateCommunity={() => {}}
      onNavigateRetrieve={() => {}}
      onMetadataUpdated={() => {}}
    />,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ExploreView", () => {
  test("shows the episode title and publication date instead of the identifier", async () => {
    installFetch();
    renderExplore();

    const list = await screen.findByLabelText("Source list");
    expect(
      await within(list).findByText("Why ERP projects fail"),
    ).toBeInTheDocument();
    expect(within(list).queryByText("UK1FYKOh-zs")).not.toBeInTheDocument();
    const march = new Date(2026, 2, 6).toLocaleDateString(undefined, {
      year: "numeric",
      month: "long",
      day: "numeric",
    });
    expect(within(list).getByText(new RegExp(march))).toBeInTheDocument();
  });

  test("selecting a kind narrows the source facet to that kind", async () => {
    const calls = installFetch();
    renderExplore();

    const facets = await screen.findByLabelText("Facet filters");
    expect(await within(facets).findByLabelText(/Gartner/)).toBeInTheDocument();

    await userEvent.click(within(facets).getByLabelText(/^youtube/));

    await waitFor(() =>
      expect(
        within(facets).queryByLabelText(/Gartner/),
      ).not.toBeInTheDocument(),
    );
    expect(
      within(facets).getByLabelText(/The ERP Perspective/),
    ).toBeInTheDocument();
    expect(
      calls.some(
        (c) =>
          c.url.startsWith("/api/sources/facets") &&
          c.url.includes("metadata=kind%3Ayoutube"),
      ),
    ).toBe(true);
  });

  test("a source selected earlier is dropped when another facet rules it out", async () => {
    const calls = installFetch();
    renderExplore();

    const facets = await screen.findByLabelText("Facet filters");
    await userEvent.click(await within(facets).findByLabelText(/Gartner/));
    await waitFor(() =>
      expect(
        calls.some(
          (c) =>
            c.url.startsWith("/api/sources?") &&
            c.url.includes("metadata=source%3AGartner"),
        ),
      ).toBe(true),
    );

    await userEvent.click(within(facets).getByLabelText(/^youtube/));

    await waitFor(() =>
      expect(
        within(facets).queryByLabelText(/Gartner/),
      ).not.toBeInTheDocument(),
    );
    const last = [...calls]
      .reverse()
      .find((c) => c.url.startsWith("/api/sources?"));
    expect(last?.url).toContain("metadata=kind%3Ayoutube");
    expect(last?.url).not.toContain("Gartner");
  });
});
