import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { SourceDetail, SourceInsight } from "../lib/api";
import { authFetch, getSourceInsights } from "../lib/api";
import { responseError } from "../lib/interface";
import { sourceTitle } from "../lib/sourceDisplay";
import MetadataEditor from "./MetadataEditor";
import Markdown from "./Markdown";
import Icon from "./Icon";
import ConfirmDialog from "./ConfirmDialog";
import { useMedia } from "../lib/useMedia";

type Props = {
  source: SourceDetail | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
  onUpdated?: (source: SourceDetail) => void;
  onDeleted?: () => void;
};
export default function SourcePanel({
  source,
  loading,
  error,
  onClose,
  onUpdated,
  onDeleted,
}: Props) {
  const compact = useMedia("(max-width: 900px)");
  const [tab, setTab] = useState("content");
  const [insights, setInsights] = useState<SourceInsight[]>([]);
  const [insightsLoading, setInsightsLoading] = useState(false);
  const [insightsError, setInsightsError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [dirty, setDirty] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [hard, setHard] = useState(false);
  const ref = useRef<HTMLElement>(null);
  const latestSourceId = useRef(source?.source_id);
  latestSourceId.current = source?.source_id;
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const open = Boolean(source || loading || error);
  function close() {
    if (dirty && !window.confirm("Discard unsaved metadata changes?")) return;
    onClose();
  }
  useEffect(() => {
    setTab("content");
    setDirty(false);
    setFeedback("");
    setConfirm(false);
    setHard(false);
  }, [source?.source_id]);
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    ref.current?.querySelector<HTMLButtonElement>(".close-button")?.focus();
    return () => {
      if (previous?.isConnected) previous.focus();
    };
  }, [open]);
  useEffect(() => {
    if (tab !== "insights" || !source) return;
    let active = true;
    setInsightsLoading(true);
    setInsightsError("");
    getSourceInsights(source.source_id)
      .then((r) => {
        if (active) setInsights(r.insights || []);
      })
      .catch((e) => {
        if (active) setInsightsError(e.message);
      })
      .finally(() => {
        if (active) setInsightsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [tab, source?.source_id]);
  async function copy(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setFeedback("Copied");
    } catch (e) {
      setFeedback(e instanceof Error ? e.message : "Unable to copy");
    }
  }
  async function remove() {
    if (!source) return;
    setDeleting(true);
    try {
      const response = await authFetch(
        `/api/sources/${source.source_id}?hard=${hard}`,
        { method: "DELETE" },
      );
      if (!response.ok) throw await responseError(response);
      onDeleted?.();
      if (latestSourceId.current === source.source_id) closeRef.current();
    } catch (e) {
      setFeedback(e instanceof Error ? e.message : "Unable to delete source");
    } finally {
      setDeleting(false);
      setConfirm(false);
    }
  }
  if (!open) return null;
  return (
    <aside
      ref={ref}
      aria-label="Source preview"
      role={compact ? "dialog" : "complementary"}
      aria-modal={compact ? true : undefined}
      className="source-panel source-panel--open"
      onKeyDown={(e) => {
        if ((e.target as HTMLElement).closest("dialog")) return;
        if (e.key === "Escape") {
          e.stopPropagation();
          close();
        }
        if (
          e.key === "Tab" &&
          window.matchMedia("(max-width: 900px)").matches
        ) {
          const focusables = Array.from(
            ref.current?.querySelectorAll<HTMLElement>(
              "button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),summary",
            ) || [],
          ).filter((el) => el.getClientRects().length);
          const first = focusables[0],
            last = focusables[focusables.length - 1];
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last?.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first?.focus();
          }
        }
      }}
    >
      <div className="source-panel__frame">
        <div className="source-panel__toolbar">
          <span>
            <Icon name="source" />
            Source inspector
          </span>
          <button type="button" className="close-button" onClick={close}>
            <Icon name="back" />
            <span>Back to results</span>
          </button>
        </div>
        <div className="source-panel__scroll">
          {source && !loading && !error ? (
            <>
              <div className="source-panel__header">
                <h2>{sourceTitle(source, "Source")}</h2>
                <p>
                  {String(
                    source.metadata.source ||
                      source.metadata.author ||
                      source.file_name ||
                      "",
                  )}
                </p>
              </div>
              <div
                className="source-detail-tabs"
                style={
                  {
                    "--active-tab": ["content", "insights", "metadata"].indexOf(
                      tab,
                    ),
                  } as CSSProperties
                }
                aria-label="Source sections"
              >
                {["content", "insights", "metadata"].map((t) => (
                  <button
                    key={t}
                    className={`source-detail-tab${tab === t ? " source-detail-tab--active" : ""}`}
                    type="button"
                    aria-pressed={tab === t}
                    onClick={() => {
                      if (
                        tab === "metadata" &&
                        dirty &&
                        t !== "metadata" &&
                        !window.confirm("Discard unsaved metadata changes?")
                      )
                        return;
                      if (t !== "metadata") setDirty(false);
                      setTab(t);
                    }}
                  >
                    {t[0].toUpperCase() + t.slice(1)}
                  </button>
                ))}
              </div>
            </>
          ) : null}
          {loading ? (
            <div
              className="loading-evidence"
              role="status"
              aria-label="Loading source"
            >
              <span />
              <span />
              <span />
            </div>
          ) : null}
          {error ? (
            <p role="alert" className="panel-state panel-state--error">
              {error}
            </p>
          ) : null}
          {source && !loading && !error ? (
            <div className="source-panel__body">
              {tab === "content" ? (
                <>
                  <Markdown>{source.markdown_content}</Markdown>
                  <a
                    className="secondary-button"
                    href={`/api/sources/${source.source_id}/download`}
                  >
                    <Icon name="download" />
                    Download source
                  </a>
                </>
              ) : tab === "insights" ? (
                <>
                  {insightsLoading ? (
                    <p className="panel-state">Loading insights…</p>
                  ) : insightsError ? (
                    <p className="panel-state--error" role="alert">
                      {insightsError}
                    </p>
                  ) : (
                    <>
                      <div className="source-insights-toolbar">
                        <span>{insights.length} linked insights</span>
                        <button
                          className="icon-button"
                          aria-label="Copy source insights JSON"
                          onClick={() =>
                            void copy(JSON.stringify(insights, null, 2))
                          }
                        >
                          <Icon name="copy" />
                        </button>
                      </div>
                      {!insights.length ? (
                        <p className="panel-state">
                          No insights extracted for this source.
                        </p>
                      ) : null}
                      {insights.map((insight, i) => (
                        <article
                          className="source-insight-card"
                          key={`${insight.chunk_id}-${insight.insight_id}`}
                        >
                          <div className="source-insight-card__topline">
                            <span>Chunk {insight.chunk_index ?? i}</span>
                            <button
                              className="icon-button"
                              aria-label="Copy insight text"
                              onClick={() => void copy(insight.insight)}
                            >
                              <Icon name="copy" />
                            </button>
                          </div>
                          <Markdown>{insight.insight}</Markdown>
                          {insight.topics.length ? (
                            <p className="source-insight-topics">
                              Topics: {insight.topics.join(", ")}
                            </p>
                          ) : null}
                          {insight.chunk_preview ? (
                            <details>
                              <summary>Supporting passage</summary>
                              <Markdown>{insight.chunk_preview}</Markdown>
                            </details>
                          ) : null}
                        </article>
                      ))}
                    </>
                  )}
                </>
              ) : (
                <>
                  <MetadataEditor
                    key={source.source_id}
                    source={source}
                    onSaved={(s) => onUpdated?.(s)}
                    onDirty={setDirty}
                  />
                  <details className="source-danger">
                    <summary>Delete source</summary>
                    <p>Remove this source from the library.</p>
                    <label className="switch">
                      <input
                        type="checkbox"
                        checked={hard}
                        onChange={(e) => setHard(e.target.checked)}
                      />
                      Permanently delete stored artifacts{" "}
                      <span className="field-default">Default: off</span>
                    </label>
                    <button
                      className="danger-button"
                      type="button"
                      disabled={deleting}
                      onClick={() => setConfirm(true)}
                    >
                      Review deletion
                    </button>
                  </details>
                </>
              )}
              {feedback ? (
                <p className="feedback-message" role="status">
                  {feedback}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
      {confirm ? (
        <ConfirmDialog
          title={
            hard
              ? "Permanently delete this source?"
              : "Remove source from the library?"
          }
          onCancel={() => setConfirm(false)}
          onConfirm={() => remove()}
        >
          <p>
            {hard
              ? "The source, its stored file, chunks, and source artifacts will be permanently removed."
              : "The source will be marked deleted. Its stored artifacts will remain."}
          </p>
          <p>{source ? sourceTitle(source) : ""}</p>
        </ConfirmDialog>
      ) : null}
    </aside>
  );
}
