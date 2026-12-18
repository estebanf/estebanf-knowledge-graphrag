import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, afterEach, describe, expect, test, vi } from "vitest";
import App from "./App";
import { AuthProvider } from "./auth/AuthContext";
import rawContract from "./test/fixtures/interface.json";
import type { Contract } from "./lib/interface";
const contract = rawContract as unknown as Contract;
const chunk = {
  score: 0.82,
  chunk: "A passage about economics.",
  chunk_id: "chunk-1",
  source_id: "source-1",
  source_path: "/test.md",
  source_metadata: { title: "Economics of GenAI", source: "Gartner" },
};
const retrieved = {
  retrieval_results: [
    {
      ...chunk,
      related: [
        {
          entity: "Economics",
          chunks: [
            { ...chunk, chunk_id: "chunk-2", chunk: "First-hop evidence." },
          ],
          second_level_related: [
            {
              entity: "Margins",
              relationship: { label: "RELATED_TO", metadata: {} },
              chunks: [
                {
                  ...chunk,
                  chunk_id: "chunk-3",
                  chunk: "Second-hop evidence.",
                },
              ],
            },
          ],
        },
      ],
    },
  ],
  insights: [],
  trace: { variants: ["original"] },
};
const source = {
  source_id: "source-1",
  file_name: "test.md",
  storage_path: "/test.md",
  metadata: { title: "Economics of GenAI", source: "Gartner" },
  markdown_content:
    "# Economics\n\nRendered body\n\n| A | B |\n|---|---|\n| 1 | 2 |",
};
const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), {
    status,
    headers: { "Content-Type": "application/json" },
  });
function install(
  overrides: Record<
    string,
    (init?: RequestInit) => Response | Promise<Response>
  > = {},
) {
  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (overrides[url]) return overrides[url](init);
    if (url === "/api/interface") return json(contract);
    if (url === "/api/sources/metadata-fields")
      return json({ fields: ["title", "kind", "source", "owner"] });
    if (url.startsWith("/api/sources/metadata-values"))
      return json({
        values: [
          { value: "article", count: 3 },
          { value: "report", count: 2 },
        ],
      });
    if (url === "/api/search")
      return json({ results: { chunks: [chunk], insights: [] } });
    if (url === "/api/retrieve") return json(retrieved);
    if (url === "/api/sources/source-1") return json(source);
    if (url.endsWith("/insights")) return json({ insights: [] });
    if (url.startsWith("/api/community/runs")) return json({ runs: [] });
    if (url === "/api/working-sets") return json({ working_sets: [] });
    return json({
      sources: [],
      reports: [],
      answers: [],
      facets: {},
      total: 0,
    });
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
function renderApp() {
  return render(
    <AuthProvider>
      <App />
    </AuthProvider>,
  );
}
const form = (name: string) =>
  within(screen.getByRole("form", { name: `${name} form` }));
async function mode(name: string) {
  await userEvent.click(screen.getByRole("button", { name }));
  await screen.findByRole("form", { name: `${name} form` });
  await waitFor(() =>
    expect(form(name).getByRole("button", { name })).toBeEnabled(),
  );
}
async function query(name: string) {
  await userEvent.type(
    form(name).getByLabelText("Semantic query"),
    "economics",
  );
  await userEvent.click(form(name).getByRole("button", { name }));
}
beforeEach(() => {
  window.history.replaceState(null, "", "#retrieve");
  vi.stubGlobal(
    "matchMedia",
    vi.fn(() => ({
      matches: false,
      addEventListener() {},
      removeEventListener() {},
    })),
  );
  Object.defineProperty(navigator, "clipboard", {
    value: { writeText: vi.fn(async () => {}) },
    configurable: true,
  });
});
afterEach(() => vi.unstubAllGlobals());
describe("Research workspace", () => {
  test("provides the approved navigation", async () => {
    install();
    renderApp();
    await screen.findByRole("heading", { name: "Follow the evidence" });
    const nav = within(
      screen.getByRole("navigation", { name: "Main navigation" }),
    );
    for (const name of [
      "Explore",
      "Research",
      "Sources",
      "Communities",
      "Library",
      "Working sets",
      "Operations",
    ])
      expect(nav.getByRole("button", { name })).toBeInTheDocument();
  });
  test("sends multi-source search scope and explicit zero score", async () => {
    const fetch = install();
    renderApp();
    await mode("Search");
    await userEvent.click(
      form("Search").getByRole("button", { name: /advanced/i }),
    );
    await userEvent.clear(form("Search").getByLabelText("Minimum score"));
    await userEvent.type(form("Search").getByLabelText("Minimum score"), "0");
    await userEvent.type(
      form("Search").getByLabelText("Source IDs"),
      "source-1{enter}source-2",
    );
    await query("Search");
    await screen.findByText("A passage about economics.");
    const call = fetch.mock.calls.find(([url]) => url === "/api/search");
    expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({
      query: "economics",
      min_score: 0,
      source_ids: ["source-1", "source-2"],
    });
  });
  test("uses effective defaults and reveals both graph hops", async () => {
    install();
    renderApp();
    await waitFor(() =>
      expect(
        form("Retrieve").getByRole("button", { name: "Retrieve" }),
      ).toBeEnabled(),
    );
    await userEvent.click(
      form("Retrieve").getByRole("button", { name: /advanced/i }),
    );
    expect(form("Retrieve").getByLabelText("Result count")).toHaveValue(
      Number(contract.defaults.RetrieveRequest.result_count),
    );
    await query("Retrieve");
    await screen.findByText("A passage about economics.");
    await userEvent.click(screen.getByText("Related chunk evidence"));
    expect(screen.getByText("First-hop evidence.")).toBeVisible();
    await userEvent.click(screen.getByText(/Margins/, { selector: "summary" }));
    expect(screen.getByText("Second-hop evidence.")).toBeVisible();
    expect(screen.getByText("Retrieval trace")).toBeInTheDocument();
  });
  test("retains results across research modes and copies all evidence", async () => {
    install();
    renderApp();
    await waitFor(() =>
      expect(
        form("Retrieve").getByRole("button", { name: "Retrieve" }),
      ).toBeEnabled(),
    );
    await query("Retrieve");
    await screen.findByText("A passage about economics.");
    await mode("Search");
    await mode("Retrieve");
    expect(form("Retrieve").getByLabelText("Semantic query")).toHaveValue(
      "economics",
    );
    await userEvent.click(screen.getByRole("button", { name: "Copy results" }));
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      JSON.stringify(retrieved, null, 2),
    );
  });
  test("opens rendered markdown and tables then returns to results", async () => {
    install();
    renderApp();
    await mode("Search");
    await query("Search");
    await userEvent.click(
      await screen.findByRole("button", { name: "View source" }),
    );
    const pane = within(
      await screen.findByRole("complementary", { name: "Source preview" }),
    );
    expect(await pane.findByText("Rendered body")).toBeInTheDocument();
    expect(pane.getByRole("table")).toBeInTheDocument();
    await userEvent.click(
      pane.getByRole("button", { name: "Back to results" }),
    );
    expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
    expect(screen.getByText("A passage about economics.")).toBeVisible();
  });
  test("edits and adds metadata with concurrency protection", async () => {
    const fetch = install({
      "/api/sources/source-1/metadata": (init) =>
        json({ ...source, metadata: JSON.parse(String(init?.body)).metadata }),
    });
    renderApp();
    await mode("Search");
    await query("Search");
    await userEvent.click(
      await screen.findByRole("button", { name: "View source" }),
    );
    const pane = within(await screen.findByRole("complementary"));
    await userEvent.click(
      await pane.findByRole("button", { name: "Metadata" }),
    );
    await userEvent.clear(pane.getByLabelText("Value for title"));
    await userEvent.type(pane.getByLabelText("Value for title"), "New title");
    await userEvent.click(pane.getByRole("button", { name: "Add metadata" }));
    await userEvent.type(pane.getByLabelText("Field name 3"), "owner");
    await userEvent.type(pane.getByLabelText("Value for owner"), "Esteban");
    await userEvent.click(pane.getByRole("button", { name: "Save changes" }));
    expect(await pane.findByText("Metadata saved")).toBeInTheDocument();
    const call = fetch.mock.calls.find(
      ([url]) => url === "/api/sources/source-1/metadata",
    );
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      metadata: { title: "New title", source: "Gartner", owner: "Esteban" },
      expected_metadata: source.metadata,
    });
  });
  test("shows conflict errors and retains metadata edits", async () => {
    install({
      "/api/sources/source-1/metadata": () =>
        json({ detail: "Metadata changed since you opened it." }, 409),
    });
    renderApp();
    await mode("Search");
    await query("Search");
    await userEvent.click(
      await screen.findByRole("button", { name: "View source" }),
    );
    const pane = within(await screen.findByRole("complementary"));
    await userEvent.click(
      await pane.findByRole("button", { name: "Metadata" }),
    );
    await userEvent.type(pane.getByLabelText("Value for title"), " revised");
    await userEvent.click(pane.getByRole("button", { name: "Save changes" }));
    expect(await pane.findByRole("alert")).toHaveTextContent(
      "Metadata changed",
    );
    expect(pane.getByLabelText("Value for title")).toHaveValue(
      "Economics of GenAI revised",
    );
  });
  test("streams answers with every retrieval override", async () => {
    const fetch = install({
      "/api/answer/stream": () =>
        new Response(
          new ReadableStream({
            start(c) {
              c.enqueue(
                new TextEncoder().encode(
                  'event: answer_delta\r\ndata: {"delta":"An answer"}\r\n\r\nevent: results\r\ndata: ' +
                    JSON.stringify(retrieved) +
                    "\r\n\r\n",
                ),
              );
              c.close();
            },
          }),
          { headers: { "Content-Type": "text/event-stream" } },
        ),
    });
    renderApp();
    await mode("Answer");
    await userEvent.click(
      form("Answer").getByRole("button", { name: /advanced/i }),
    );
    await userEvent.clear(
      form("Answer").getByLabelText("Entity confidence threshold"),
    );
    await userEvent.type(
      form("Answer").getByLabelText("Entity confidence threshold"),
      "0",
    );
    await query("Answer");
    expect(await screen.findByText("An answer")).toBeInTheDocument();
    expect(screen.getByText("A passage about economics.")).toBeVisible();
    const call = fetch.mock.calls.find(([url]) => url === "/api/answer/stream");
    expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({
      entity_confidence_threshold: 0,
      first_hop_similarity_threshold:
        contract.defaults.AnswerRequest.first_hop_similarity_threshold,
      filters: {},
    });
  });
  test("Operations includes ingestion, worker, listing, and saved data operations", async () => {
    install();
    renderApp();
    await userEvent.click(
      within(
        screen.getByRole("navigation", { name: "Main navigation" }),
      ).getByRole("button", { name: "Operations" }),
    );
    const area = await screen.findByLabelText("Area");
    for (const name of [
      "Jobs",
      "Workers",
      "Ingest",
      "Prepare",
      "Chunks",
      "Insights",
      "Auth",
      "Sources",
      "Themes",
      "Answers",
      "Working sets",
    ])
      expect(within(area).getByRole("option", { name })).toBeInTheDocument();
  });
});

describe("Scope and asynchronous edit safety", () => {
  test("builds an any-of metadata filter without requiring JSON", async () => {
    const fetch = install();
    renderApp();
    await mode("Search");
    await userEvent.click(
      form("Search").getByRole("button", { name: /advanced/i }),
    );
    await userEvent.click(
      form("Search").getByRole("button", { name: "Add field" }),
    );
    await userEvent.selectOptions(
      form("Search").getByLabelText("Filters field 1"),
      "kind",
    );
    await userEvent.selectOptions(
      form("Search").getByLabelText("Filters type 1"),
      "list",
    );
    await userEvent.type(
      form("Search").getByLabelText("Filters value 1.1"),
      "article",
    );
    await userEvent.click(
      form("Search").getByRole("button", { name: "Add value" }),
    );
    await userEvent.type(
      form("Search").getByLabelText("Filters value 1.2"),
      "report",
    );
    await query("Search");
    await screen.findByText("A passage about economics.");
    const call = fetch.mock.calls.find(([url]) => url === "/api/search");
    expect(JSON.parse(String(call?.[1]?.body)).filters).toEqual({
      kind: ["article", "report"],
    });
  });
  test("honors the offset entered in source listing options", async () => {
    const fetch = install();
    renderApp();
    await userEvent.click(
      within(
        screen.getByRole("navigation", { name: "Main navigation" }),
      ).getByRole("button", { name: "Sources" }),
    );
    const sources = within(
      await screen.findByRole("form", { name: "Source filters" }),
    );
    await userEvent.click(sources.getByRole("button", { name: /All filters/ }));
    await userEvent.type(
      sources.getByLabelText("Search source metadata"),
      "economics",
    );
    await userEvent.clear(sources.getByLabelText("Offset"));
    await userEvent.type(sources.getByLabelText("Offset"), "40");
    await waitFor(() =>
      expect(sources.getByRole("button", { name: "Search" })).toBeEnabled(),
    );
    await userEvent.click(sources.getByRole("button", { name: "Search" }));
    await waitFor(() =>
      expect(
        fetch.mock.calls.some(
          ([url]) =>
            String(url).includes("offset=40") &&
            String(url).includes("q=economics"),
        ),
      ).toBe(true),
    );
  });
  test("a slow save cannot replace a different source in the inspector", async () => {
    let finish!: (r: Response) => void;
    const other = {
      ...source,
      source_id: "source-2",
      metadata: { title: "Second source" },
    };
    install({
      "/api/search": () =>
        json({
          results: {
            chunks: [
              chunk,
              {
                ...chunk,
                chunk_id: "other-chunk",
                source_id: "source-2",
                source_metadata: other.metadata,
              },
            ],
            insights: [],
          },
        }),
      "/api/sources/source-2": () => json(other),
      "/api/sources/source-1/metadata": () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    });
    renderApp();
    await mode("Search");
    await query("Search");
    await userEvent.click(
      (await screen.findAllByRole("button", { name: "View source" }))[0],
    );
    let pane = within(await screen.findByRole("complementary"));
    await userEvent.click(
      await pane.findByRole("button", { name: "Metadata" }),
    );
    await userEvent.click(pane.getByRole("button", { name: "Save changes" }));
    expect(pane.getByLabelText("Value for title")).toBeDisabled();
    await userEvent.click(
      screen.getAllByRole("button", { name: "View source" })[1],
    );
    pane = within(await screen.findByRole("complementary"));
    await pane.findByRole("heading", { name: "Second source" });
    await act(async () => {
      finish(
        json({
          ...source,
          metadata: { ...source.metadata, title: "Old source updated" },
        }),
      );
    });
    await waitFor(() =>
      expect(
        pane.getByRole("heading", { name: "Second source" }),
      ).toBeInTheDocument(),
    );
    expect(
      pane.queryByRole("heading", { name: "Old source updated" }),
    ).not.toBeInTheDocument();
  });
});

describe("Metadata enhancements", () => {
  test("edits a missing title and renames the stored source independently", async () => {
    const withoutTitle = {
      ...source,
      name: "Original source name",
      metadata: { source: "Gartner" },
    };
    const fetch = install({
      "/api/sources/source-1": () => json(withoutTitle),
      "/api/sources/source-1/metadata": (init) => {
        const body = JSON.parse(String(init?.body));
        return json({
          ...withoutTitle,
          name: body.name,
          metadata: body.metadata,
        });
      },
    });
    renderApp();
    await mode("Search");
    await query("Search");
    await userEvent.click(
      await screen.findByRole("button", { name: "View source" }),
    );
    const pane = within(await screen.findByRole("complementary"));
    await userEvent.click(
      await pane.findByRole("button", { name: "Metadata" }),
    );
    expect(pane.getByLabelText("Value for title")).toHaveValue("");
    await userEvent.type(
      pane.getByLabelText("Value for title"),
      "Display title",
    );
    await userEvent.clear(pane.getByLabelText("Source name"));
    await userEvent.type(pane.getByLabelText("Source name"), "Stored name");
    await userEvent.click(pane.getByRole("button", { name: "Save changes" }));
    await pane.findByText("Metadata saved");
    expect(
      pane.getByRole("heading", { name: "Display title" }),
    ).toBeInTheDocument();
    const call = fetch.mock.calls.find(
      ([url]) => url === "/api/sources/source-1/metadata",
    );
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({
      metadata: { source: "Gartner", title: "Display title" },
      expected_metadata: withoutTitle.metadata,
      name: "Stored name",
      expected_name: "Original source name",
    });
  });

  test.each(["Search", "Retrieve"])(
    "%s offers database fields and autocompletes values",
    async (name) => {
      const fetch = install();
      renderApp();
      if (name === "Search") await mode(name);
      await userEvent.click(
        form(name).getByRole("button", { name: /advanced/i }),
      );
      await userEvent.click(
        form(name).getByRole("button", { name: "Add field" }),
      );
      const field = form(name).getByRole("combobox", {
        name: "Filters field 1",
      });
      await waitFor(() =>
        expect(
          within(field).getByRole("option", { name: "owner" }),
        ).toBeInTheDocument(),
      );
      await userEvent.selectOptions(field, "owner");
      const value = form(name).getByLabelText("Filters value 1");
      await userEvent.type(value, "art");
      await waitFor(() =>
        expect(
          fetch.mock.calls.some(([url]) =>
            String(url).includes("metadata-values?key=owner&q=art"),
          ),
        ).toBe(true),
      );
      await waitFor(() =>
        expect(
          document
            .getElementById(value.getAttribute("list")!)
            ?.querySelector('option[value="article"]'),
        ).toBeTruthy(),
      );
    },
  );

  test("reviews and applies a typed metadata patch to selected sources only", async () => {
    const showModal = vi
      .spyOn(HTMLDialogElement.prototype, "showModal")
      .mockImplementation(function (this: HTMLDialogElement) {
        this.setAttribute("open", "");
      });
    const close = vi
      .spyOn(HTMLDialogElement.prototype, "close")
      .mockImplementation(function (this: HTMLDialogElement) {
        this.removeAttribute("open");
      });
    try {
      const listing = {
        sources: [
          { ...source, insight_count: 0, created_at: "2026-12-17" },
          {
            ...source,
            source_id: "source-2",
            metadata: { title: "Second source" },
            insight_count: 0,
            created_at: "2026-12-17",
          },
        ],
        total: 2,
        limit: 20,
        offset: 0,
      };
      const fetch = install({
        "/api/sources?limit=20&offset=0": () => json(listing),
        "/api/sources/metadata": () => json({ updated: 2 }),
      });
      renderApp();
      await userEvent.click(
        within(
          screen.getByRole("navigation", { name: "Main navigation" }),
        ).getByRole("button", { name: "Sources" }),
      );
      await userEvent.click(
        await screen.findByRole("checkbox", {
          name: "Select all sources on this page",
        }),
      );
      await userEvent.click(
        screen.getByRole("button", { name: "Edit metadata" }),
      );
      const editor = within(
        await screen.findByRole("dialog", {
          name: "Edit metadata for 2 sources",
        }),
      );
      const fieldInput = editor.getByLabelText("Bulk field 1");
      await waitFor(() =>
        expect(
          document
            .getElementById(fieldInput.getAttribute("list")!)
            ?.querySelector('option[value="owner"]'),
        ).toBeTruthy(),
      );
      await userEvent.type(editor.getByLabelText("Bulk field 1"), "review");
      await userEvent.selectOptions(
        editor.getByLabelText("Bulk type 1"),
        "json",
      );
      fireEvent.change(editor.getByLabelText("Bulk value 1"), {
        target: { value: '{"done":true}' },
      });
      await userEvent.click(editor.getByRole("button", { name: "Add field" }));
      await userEvent.type(editor.getByLabelText("Bulk field 2"), "obsolete");
      await userEvent.selectOptions(
        editor.getByLabelText("Bulk action 2"),
        "remove",
      );
      await userEvent.click(
        editor.getByRole("button", { name: "Review changes" }),
      );
      expect(
        fetch.mock.calls.some(([url]) => url === "/api/sources/metadata"),
      ).toBe(false);
      await userEvent.click(
        editor.getByRole("button", { name: "Apply to 2 sources" }),
      );
      await editor.findByText("Metadata updated for 2 sources.");
      const call = fetch.mock.calls.find(
        ([url]) => url === "/api/sources/metadata",
      );
      expect(JSON.parse(String(call?.[1]?.body))).toEqual({
        source_ids: ["source-1", "source-2"],
        metadata: { review: { done: true } },
        remove_keys: ["obsolete"],
      });
    } finally {
      showModal.mockRestore();
      close.mockRestore();
    }
  });
});
