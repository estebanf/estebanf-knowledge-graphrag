import { useEffect, useState } from "react";
import {
  deleteAnswer,
  getAnswer,
  getTheme,
  listAnswers,
  listThemes,
  regenerateTheme,
  type SavedAnswer,
  type ThemeReportDetail,
  type ThemeReportSummary,
} from "../lib/api";
import { useInterface } from "../components/InterfaceContext";
import Markdown from "../components/Markdown";
import FieldHelp from "../components/FieldHelp";
import ConfirmDialog from "../components/ConfirmDialog";
import Icon from "../components/Icon";
import ListingOptions from "../components/ListingOptions";

type Props = { onView: (id: string) => void; initialThemeId?: string };
export default function LibraryView({ onView, initialThemeId }: Props) {
  const contract = useInterface();
  const [tab, setTab] = useState("themes");
  const [limit, setLimit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [revision, setRevision] = useState(0);
  const [themes, setThemes] = useState<ThemeReportSummary[]>([]);
  const [answers, setAnswers] = useState<SavedAnswer[]>([]);
  const [total, setTotal] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [report, setReport] = useState<ThemeReportDetail | null>(null);
  const [answer, setAnswer] = useState<SavedAnswer | null>(null);
  const [detailBusy, setDetailBusy] = useState(false);
  const [model, setModel] = useState("");
  const [regenerating, setRegenerating] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [feedback, setFeedback] = useState("");
  useEffect(() => {
    if (initialThemeId) {
      setTab("themes");
      setSelectedId(initialThemeId);
    }
  }, [initialThemeId]);
  useEffect(() => {
    let active = true;
    setBusy(true);
    setError("");
    const request =
      tab === "themes" ? listThemes(limit, offset) : listAnswers(limit, offset);
    request
      .then((r) => {
        if (!active) return;
        if ("reports" in r) setThemes(r.reports || []);
        else setAnswers(r.answers || []);
        setTotal(r.total || 0);
      })
      .catch((e) => {
        if (active) setError(e.message);
      })
      .finally(() => {
        if (active) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, [tab, limit, offset, revision]);
  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    setDetailBusy(true);
    setError("");
    setFeedback("");
    setReport(null);
    setAnswer(null);
    async function load() {
      try {
        if (tab === "themes") {
          const r = await getTheme(selectedId);
          if (active) {
            setReport(r);
            if (r.status === "generating") timer = setTimeout(load, 2000);
          }
        } else {
          const a = await getAnswer(selectedId);
          if (active) setAnswer(a);
        }
      } catch (e) {
        if (active)
          setError(e instanceof Error ? e.message : "Unable to load item");
      } finally {
        if (active) setDetailBusy(false);
      }
    }
    void load();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [selectedId, tab]);
  function switchTab(next: string) {
    setTab(next);
    setOffset(0);
    setSelectedId("");
    setReport(null);
    setAnswer(null);
    setError("");
  }
  async function regenerate() {
    if (!report) return;
    setRegenerating(true);
    setError("");
    try {
      const r = await regenerateTheme(report.id, model || undefined);
      setSelectedId(r.id);
      setRevision((r) => r + 1);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to regenerate report");
    } finally {
      setRegenerating(false);
    }
  }
  async function remove() {
    if (!answer) return;
    try {
      await deleteAnswer(answer.id);
      setSelectedId("");
      setAnswer(null);
      setRevision((r) => r + 1);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to delete answer");
    } finally {
      setConfirm(false);
    }
  }
  async function copy(value: string) {
    try {
      await navigator.clipboard.writeText(value);
      setFeedback("Copied");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to copy");
    }
  }
  const items = tab === "themes" ? themes : answers;
  return (
    <div className="content">
      <div className="tabs" aria-label="Library sections">
        <button
          className={`tab${tab === "themes" ? " tab--active" : ""}`}
          aria-pressed={tab === "themes"}
          onClick={() => switchTab("themes")}
        >
          Theme reports
        </button>
        <button
          className={`tab${tab === "answers" ? " tab--active" : ""}`}
          aria-pressed={tab === "answers"}
          onClick={() => switchTab("answers")}
        >
          Saved answers
        </button>
      </div>
      {error ? (
        <p className="panel-state--error" role="alert">
          {error}
        </p>
      ) : null}
      {feedback ? (
        <p className="feedback-message" role="status">
          <Icon name="check" />
          {feedback}
        </p>
      ) : null}
      {selectedId ? (
        <>
          <div className="community-actions">
            <button
              className="secondary-button"
              onClick={() => {
                setSelectedId("");
                setReport(null);
                setAnswer(null);
              }}
            >
              <Icon name="back" />
              Back to {tab === "themes" ? "reports" : "answers"}
            </button>
          </div>
          {detailBusy ? (
            <div
              className="loading-evidence"
              role="status"
              aria-label="Loading library item"
            >
              <span />
              <span />
              <span />
            </div>
          ) : null}
          {report ? (
            <section className="theme-report-detail">
              <div className="results-panel__header">
                <h2>Theme report</h2>
                <span
                  className={`run-status-badge run-status-badge--${report.status}`}
                >
                  {report.status}
                </span>
              </div>
              <p className="field-default">
                {report.model} / {new Date(report.created_at).toLocaleString()}
              </p>
              {report.status === "generating" ? (
                <p className="panel-state" role="status">
                  Generating the report. This view updates as the server
                  finishes.
                </p>
              ) : null}
              {report.status === "failed" ||
              report.failed_community_ids?.length ? (
                <p className="panel-state--error">
                  {report.failed_community_ids?.length
                    ? `Failed community IDs: ${report.failed_community_ids.join(", ")}`
                    : "Report generation failed."}
                </p>
              ) : null}
              {report.report?.narrative ? (
                <section className="theme-narrative">
                  <Markdown>{report.report.narrative}</Markdown>
                </section>
              ) : null}
              <div className="theme-buckets">
                {report.report?.buckets?.map((b, i) => (
                  <article className="theme-bucket" key={i}>
                    <h3>{b.name}</h3>
                    <p className="theme-bucket__why">{b.why}</p>
                    <p className="field-default">
                      {b.member_community_labels.join(", ")}
                    </p>
                  </article>
                ))}
              </div>
              <div className="community-cards">
                {report.report?.communities?.map((c, i) => (
                  <article className="community-card" key={i}>
                    <div className="community-card__header">
                      <h3>{c.label}</h3>
                      <span>
                        {c.community_type}
                        {c.cross_source ? " / Cross-source" : ""}
                      </span>
                    </div>
                    <Markdown>{c.summary}</Markdown>
                    <p className="field-default">Confidence: {c.confidence}</p>
                    {c.key_entities?.length ? (
                      <p className="community-card__entities">
                        Key entities: {c.key_entities.join(", ")}
                      </p>
                    ) : null}
                    {c.key_sources?.length ? (
                      <p className="community-card__sources">
                        Key sources: {c.key_sources.join(", ")}
                      </p>
                    ) : null}
                    <details>
                      <summary>Evidence & entities</summary>
                      {c.evidence_chunks?.map((e, j) => (
                        <div className="community-card__evidence-chunk" key={j}>
                          <p className="community-card__evidence-source">
                            {e.source}
                          </p>
                          <Markdown>{e.content}</Markdown>
                        </div>
                      ))}
                      <p className="field-default">
                        {c.all_entities?.join(", ")}
                      </p>
                    </details>
                  </article>
                ))}
              </div>
              {report.report?.cleanup_recommendations?.length ? (
                <section className="theme-cleanup">
                  <h3>Cleanup recommendations</h3>
                  <ul>
                    {report.report.cleanup_recommendations.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </section>
              ) : null}
              <div className="theme-generation">
                <label>
                  Regeneration model
                  <FieldHelp text="Model to use when regenerating this report. Omit to use the effective server default." />
                  <input
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                    placeholder={String(
                      contract?.defaults.RegenerateThemeRequest?.model || "",
                    )}
                  />
                  <span className="field-default">
                    Default:{" "}
                    {String(
                      contract?.defaults.RegenerateThemeRequest?.model ||
                        contract?.defaults.ThemeRequest?.model ||
                        "Loading…",
                    )}
                  </span>
                </label>
                <button
                  className="primary-button"
                  disabled={regenerating || report.status === "generating"}
                  onClick={() => void regenerate()}
                >
                  {regenerating ? "Submitting…" : "Regenerate"}
                </button>
                <button
                  className="secondary-button"
                  onClick={() => void copy(JSON.stringify(report, null, 2))}
                >
                  <Icon name="copy" />
                  Copy report JSON
                </button>
              </div>
              <details className="trace-view">
                <summary>Full report JSON</summary>
                <pre>{JSON.stringify(report, null, 2)}</pre>
              </details>
            </section>
          ) : null}
          {answer ? (
            <section className="saved-answer-detail">
              <h2 className="saved-answer__question">{answer.question}</h2>
              <p className="field-default">
                {answer.model} / {new Date(answer.created_at).toLocaleString()}
              </p>
              <div className="saved-answer__body">
                <Markdown>{answer.answer}</Markdown>
              </div>
              <h3>Saved evidence</h3>
              {answer.evidence_snapshot?.map((e, i) => (
                <article className="saved-answer__evidence-item" key={i}>
                  <button
                    className="ghost-button"
                    onClick={() => onView(e.source_id)}
                  >
                    <Icon name="source" />
                    {e.source_name || e.source_id}
                  </button>
                  <Markdown>{e.text}</Markdown>
                </article>
              ))}
              <details className="trace-view">
                <summary>Saved retrieval parameters</summary>
                <pre>{JSON.stringify(answer.params, null, 2)}</pre>
              </details>
              <div className="community-actions">
                <button
                  className="secondary-button"
                  onClick={() => void copy(answer.answer)}
                >
                  <Icon name="copy" />
                  Copy answer
                </button>
                <button
                  className="danger-button"
                  onClick={() => setConfirm(true)}
                >
                  Delete answer
                </button>
              </div>
            </section>
          ) : null}
        </>
      ) : (
        <section className="results-panel">
          <div className="results-panel__header">
            <h2>{tab === "themes" ? "Theme reports" : "Saved answers"}</h2>
            <span>{total} items</span>
          </div>
          <ListingOptions
            path={tab === "themes" ? "/api/themes" : "/api/answers"}
            limit={limit}
            offset={offset}
            onApply={(nextLimit, nextOffset) => {
              setLimit(nextLimit);
              setOffset(nextOffset);
            }}
          />
          {busy ? (
            <p className="panel-state" role="status">
              Loading…
            </p>
          ) : !items.length ? (
            <div className="empty-state">
              <Icon name="library" />
              <h3>
                {tab === "themes"
                  ? "No theme reports yet"
                  : "No saved answers yet"}
              </h3>
              <p>
                {tab === "themes"
                  ? "Generate a report from a completed community run."
                  : "Save an answer from the Answer view."}
              </p>
            </div>
          ) : null}
          {items.map((item) => (
            <article className="run-history-item" key={item.id}>
              <div className="run-history-item__info">
                {"question" in item ? (
                  <strong>{item.question}</strong>
                ) : (
                  <span
                    className={`run-status-badge run-status-badge--${item.status}`}
                  >
                    {item.status}
                  </span>
                )}
                <span>{item.model}</span>
                <span className="run-history-item__date">
                  {new Date(item.created_at).toLocaleString()}
                </span>
              </div>
              <button
                className="ghost-button"
                onClick={() => setSelectedId(item.id)}
              >
                Open
              </button>
            </article>
          ))}
          <div className="source-paginator">
            <button
              className="secondary-button"
              disabled={busy || offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              Previous
            </button>
            <span>
              {offset + Math.min(1, items.length)}–{offset + items.length} of{" "}
              {total}
            </span>
            <button
              className="secondary-button"
              disabled={busy || offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              Next
            </button>
          </div>
        </section>
      )}
      {confirm ? (
        <ConfirmDialog
          title="Permanently delete this answer?"
          onCancel={() => setConfirm(false)}
          onConfirm={() => remove()}
        >
          <p>
            The answer and its saved evidence snapshot will be removed. The
            original sources are retained.
          </p>
        </ConfirmDialog>
      ) : null}
    </div>
  );
}
