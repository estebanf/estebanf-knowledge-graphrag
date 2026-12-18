type SourceLike = {
  source_id?: string;
  name?: string | null;
  file_name?: string | null;
  metadata?: Record<string, unknown> | null;
};

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})$/;

// Episode / article title first; the stored name is usually just the file or video identifier.
export function sourceTitle(source: SourceLike, fallback = ""): string {
  return (
    (typeof source.metadata?.title === "string"
      ? source.metadata.title.trim()
      : "") ||
    source.name ||
    source.file_name ||
    source.source_id ||
    fallback
  );
}

// The publication date from metadata when there is one, otherwise the import timestamp.
// A bare YYYY-MM-DD is read as a local calendar date so it never slips a day with the timezone.
export function sourceDate(
  source: SourceLike & { created_at?: string },
): string {
  const published =
    typeof source.metadata?.date === "string"
      ? source.metadata.date.trim()
      : "";
  const iso = published ? ISO_DATE.exec(published) : null;
  const date = iso
    ? new Date(Number(iso[1]), Number(iso[2]) - 1, Number(iso[3]))
    : new Date(source.created_at ?? "");
  if (Number.isNaN(date.getTime())) return published || source.created_at || "";
  return date.toLocaleDateString(undefined, {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
}
