import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "./auth/AuthContext";
import { Login } from "./auth/Login";
import SourcePanel from "./components/SourcePanel";
import Icon from "./components/Icon";
import { InterfaceProvider } from "./components/InterfaceContext";
import { useMedia } from "./lib/useMedia";
import { getSource, type SourceDetail } from "./lib/api";
import ResearchView from "./views/ResearchView";
import CommunityView from "./views/CommunityView";
import ExploreView from "./views/ExploreView";
import SourcesView from "./views/SourcesView";
import LibraryView from "./views/LibraryView";
import WorkingSetsView from "./views/WorkingSetsView";
import ToolsView from "./views/ToolsView";

type Mode =
  | "explore"
  | "search"
  | "retrieve"
  | "answer"
  | "sources"
  | "community"
  | "library"
  | "working_sets"
  | "tools";
const NAV: { mode: Mode; label: string; icon: string }[] = [
  { mode: "explore", label: "Explore", icon: "explore" },
  { mode: "retrieve", label: "Research", icon: "retrieve" },
  { mode: "sources", label: "Sources", icon: "source" },
  { mode: "community", label: "Communities", icon: "community" },
  { mode: "library", label: "Library", icon: "library" },
  { mode: "working_sets", label: "Working sets", icon: "folder" },
  { mode: "tools", label: "Operations", icon: "tools" },
];
const MODES: Mode[] = [
  "explore",
  "search",
  "retrieve",
  "answer",
  "sources",
  "community",
  "library",
  "working_sets",
  "tools",
];
function locationState() {
  const [raw, query] = window.location.hash.slice(1).split("?");
  return {
    mode: MODES.includes(raw as Mode) ? (raw as Mode) : "retrieve",
    source: new URLSearchParams(query).get("source"),
  };
}
export default function App() {
  const { state } = useAuth();
  if (state.status === "loading")
    return (
      <div className="app-loading" role="status">
        Loading your workspace…
      </div>
    );
  if (state.status === "anonymous") return <Login />;
  return (
    <InterfaceProvider>
      <Authenticated />
    </InterfaceProvider>
  );
}
function Authenticated() {
  const { logout, state } = useAuth();
  const [mode, setMode] = useState<Mode>(() => locationState().mode);
  const [visited, setVisited] = useState<Set<Mode>>(
    () => new Set([locationState().mode]),
  );
  const [menu, setMenu] = useState(false);
  const mobile = useMedia("(max-width: 640px)");
  const compact = useMedia("(max-width: 900px)");
  const sidebar = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!menu || !mobile) return;
    const previous = document.activeElement as HTMLElement | null;
    sidebar.current
      ?.querySelector<HTMLButtonElement>(".mobile-menu-close")
      ?.focus();
    return () => {
      if (previous?.isConnected) previous.focus();
    };
  }, [menu, mobile]);
  useEffect(() => {
    if (!mobile) setMenu(false);
  }, [mobile]);
  const [previewSource, setPreviewSource] = useState<SourceDetail | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [scopeIds, setScopeIds] = useState<string[] | undefined>();
  const [libraryThemeId, setLibraryThemeId] = useState<string | undefined>();
  const requestId = useRef(0);
  const inspect = useCallback(async (sourceId: string) => {
    const current = ++requestId.current;
    setPreviewLoading(true);
    setPreviewSource(null);
    setPreviewError(null);
    try {
      const response = await getSource(sourceId);
      if (requestId.current === current) setPreviewSource(response);
    } catch (e) {
      if (requestId.current === current)
        setPreviewError(
          e instanceof Error ? e.message : "Unable to load source",
        );
    } finally {
      if (requestId.current === current) setPreviewLoading(false);
    }
  }, []);
  const hide = useCallback(() => {
    requestId.current++;
    setPreviewSource(null);
    setPreviewError(null);
    setPreviewLoading(false);
  }, []);
  useEffect(() => {
    function sync() {
      const next = locationState();
      setMode(next.mode);
      setVisited((v) => new Set([...v, next.mode]));
      if (next.source) void inspect(next.source);
      else hide();
    }
    sync();
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, [inspect, hide]);
  function navigate(next: Mode, ids?: string[]) {
    if (ids !== undefined) setScopeIds(ids);
    setMode(next);
    setVisited((v) => new Set([...v, next]));
    setMenu(false);
    window.history.pushState(null, "", `#${next}`);
    hide();
  }
  function view(id: string) {
    window.history.pushState(
      null,
      "",
      `#${mode}?source=${encodeURIComponent(id)}`,
    );
    void inspect(id);
  }
  function close() {
    window.history.pushState(null, "", `#${mode}`);
    hide();
  }
  function metadataUpdated() {
    window.dispatchEvent(new Event("source-metadata-updated"));
    setRevision((r) => r + 1);
    if (previewSource) void inspect(previewSource.source_id);
  }
  const username = state.status === "authenticated" ? state.user.username : "";
  const research = ["search", "retrieve", "answer"].includes(mode);
  const open = Boolean(previewSource || previewLoading || previewError);
  const current = NAV.find((n) => n.mode === mode)?.label || "Research";
  return (
    <div className={`app-shell${open ? " app-shell--inspecting" : ""}`}>
      <a
        className="skip-link"
        hidden={(open && compact) || (menu && mobile)}
        href="#workspace-main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("workspace-main")?.focus();
          document.getElementById("workspace-main")?.scrollIntoView();
        }}
      >
        Skip to workspace
      </a>
      <nav
        ref={sidebar}
        inert={open && compact ? true : undefined}
        onKeyDown={(e) => {
          if (!menu || !mobile) return;
          if (e.key === "Escape") {
            e.stopPropagation();
            setMenu(false);
          }
          if (e.key === "Tab") {
            const buttons = Array.from(
              sidebar.current?.querySelectorAll<HTMLButtonElement>("button") ||
                [],
            ).filter((el) => el.getClientRects().length);
            const first = buttons[0],
              last = buttons[buttons.length - 1];
            if (e.shiftKey && document.activeElement === first) {
              e.preventDefault();
              last?.focus();
            } else if (!e.shiftKey && document.activeElement === last) {
              e.preventDefault();
              first?.focus();
            }
          }
        }}
        className={`sidebar${menu ? " sidebar--mobile-open" : ""}`}
        aria-label="Main navigation"
      >
        <div className="sidebar__brand">
          <span className="brand-mark">e</span>
          <div>
            <span className="sidebar__title">estebanf</span>
            <span className="sidebar__subtitle">Knowledge workspace</span>
          </div>
          <button
            className="mobile-menu-close icon-button"
            aria-label="Close navigation"
            onClick={() => setMenu(false)}
          >
            <Icon name="close" />
          </button>
        </div>
        <ul className="sidebar__nav">
          {NAV.map((item) => (
            <li key={item.mode}>
              <button
                className={`sidebar__nav-item${mode === item.mode || (item.mode === "retrieve" && research) ? " sidebar__nav-item--active" : ""}`}
                aria-label={item.label}
                onClick={() => navigate(item.mode)}
                aria-current={
                  mode === item.mode || (item.mode === "retrieve" && research)
                    ? "page"
                    : undefined
                }
              >
                <Icon name={item.icon} />
                <span>{item.label}</span>
              </button>
            </li>
          ))}
        </ul>
        <div className="sidebar__footer">
          <span className="user-avatar">
            {username.slice(0, 2).toUpperCase()}
          </span>
          <span className="sidebar__username">{username}</span>
          <button
            className="sidebar__logout"
            aria-label="Sign out"
            onClick={() => void logout()}
          >
            <Icon name="logout" />
          </button>
        </div>
      </nav>
      {menu ? (
        <button
          className="navigation-scrim"
          aria-label="Close navigation"
          onClick={() => setMenu(false)}
        />
      ) : null}
      <div className="app-workspace" inert={menu && mobile ? true : undefined}>
        <header
          className="workspace-topbar"
          inert={open && compact ? true : undefined}
        >
          <div className="workspace-location">
            <span>Workspace</span>
            <span>/</span>
            <strong>{current}</strong>
          </div>
          <button
            className="mobile-menu-button icon-button"
            aria-label="Open navigation"
            aria-expanded={menu}
            onClick={() => setMenu(!menu)}
          >
            <Icon name="menu" />
          </button>
          <span className="workspace-owner">Personal library</span>
        </header>
        <div className="workspace-layout">
          <main
            id="workspace-main"
            className="main-shell"
            tabIndex={-1}
            inert={open && compact ? true : undefined}
          >
            <header className="page-heading">
              <h1>{research ? "Follow the evidence" : current}</h1>
              <p>
                {research
                  ? "Your sources, insights, and the connections between them"
                  : mode === "sources"
                    ? "Read sources and manage their metadata"
                    : mode === "tools"
                      ? "Ingestion, jobs, workers, and every API operation"
                      : mode === "explore"
                        ? "Browse your corpus by topic and source"
                        : mode === "community"
                          ? "Find shared themes across your sources"
                          : mode === "library"
                            ? "Return to saved answers and theme reports"
                            : "Organize sources for focused research"}
              </p>
            </header>
            {research ? (
              <div className="research-mode-tabs" aria-label="Research mode">
                {(["search", "retrieve", "answer"] as const).map((m) => (
                  <button
                    className={`research-mode-tab${mode === m ? " is-active" : ""}`}
                    key={m}
                    aria-pressed={mode === m}
                    onClick={() => navigate(m, scopeIds)}
                  >
                    <Icon name={m} />
                    {m[0].toUpperCase() + m.slice(1)}
                  </button>
                ))}
              </div>
            ) : null}
            {MODES.filter((m) => visited.has(m)).map((m) => (
              <div key={m} hidden={mode !== m} className="mode-view">
                {["search", "retrieve", "answer"].includes(m) ? (
                  <ResearchView
                    mode={m as "search" | "retrieve" | "answer"}
                    onView={view}
                    onCopyChunk={(text) => navigator.clipboard.writeText(text)}
                    initialSourceIds={scopeIds}
                  />
                ) : m === "explore" ? (
                  <ExploreView
                    onMetadataUpdated={metadataUpdated}
                    revision={revision}
                    onView={view}
                    onNavigateCommunity={(ids) => navigate("community", ids)}
                    onNavigateRetrieve={(ids) => navigate("retrieve", ids)}
                  />
                ) : m === "sources" ? (
                  <SourcesView
                    onView={view}
                    revision={revision}
                    onMetadataUpdated={metadataUpdated}
                  />
                ) : m === "community" ? (
                  <CommunityView
                    onView={view}
                    initialSourceIds={scopeIds}
                    onNavigateTheme={(id) => {
                      setLibraryThemeId(id);
                      navigate("library");
                    }}
                  />
                ) : m === "library" ? (
                  <LibraryView onView={view} initialThemeId={libraryThemeId} />
                ) : m === "working_sets" ? (
                  <WorkingSetsView
                    onView={view}
                    onNavigateCommunity={(ids) => navigate("community", ids)}
                    onNavigateRetrieve={(ids) => navigate("retrieve", ids)}
                  />
                ) : (
                  <ToolsView onView={view} />
                )}
              </div>
            ))}
          </main>
          <SourcePanel
            source={previewSource}
            loading={previewLoading}
            error={previewError}
            onClose={close}
            onUpdated={(s) => {
              window.dispatchEvent(new Event("source-metadata-updated"));
              setPreviewSource((current) =>
                current?.source_id === s.source_id ? s : current,
              );
              setRevision((r) => r + 1);
            }}
            onDeleted={() => setRevision((r) => r + 1)}
          />
        </div>
      </div>
      <nav
        className="mobile-bottom-nav"
        aria-label="Mobile navigation"
        inert={menu && mobile ? true : undefined}
      >
        <button
          className={mode === "explore" ? "is-active" : ""}
          onClick={() => navigate("explore")}
        >
          <Icon name="explore" />
          Explore
        </button>
        <button
          className={research ? "is-active" : ""}
          onClick={() => navigate("retrieve")}
        >
          <Icon name="retrieve" />
          Research
        </button>
        <button
          className={mode === "sources" ? "is-active" : ""}
          onClick={() => navigate("sources")}
        >
          <Icon name="source" />
          Sources
        </button>
        <button aria-expanded={menu} onClick={() => setMenu(!menu)}>
          <Icon name="menu" />
          More
        </button>
      </nav>
    </div>
  );
}
