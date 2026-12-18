import type { CSSProperties } from "react";

const paths: Record<string, string> = {
  search: "m21 21-4.4-4.4 M19 11a8 8 0 1 1-16 0 8 8 0 0 1 16 0",
  explore: "M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20 M16 8l-2 6-6 2 2-6z",
  retrieve:
    "M8 3H5a2 2 0 0 0-2 2v3 M16 3h3a2 2 0 0 1 2 2v3 M21 16v3a2 2 0 0 1-2 2h-3 M8 21H5a2 2 0 0 1-2-2v-3 M15 10a5 5 0 1 1-10 0 5 5 0 0 1 10 0 m-1 4 4 4",
  source:
    "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z M14 2v6h6 M8 12h8 M8 16h6",
  community:
    "M12 8V3 M12 16v5 M8 12H3 M16 12h5 M15 9l4-4 M9 15l-4 4 M9 9 5 5 M15 15l4 4 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  answer:
    "M21 11a8 8 0 0 1-8 8H7l-5 3 2-6a8 8 0 0 1-2-5 8 8 0 0 1 8-8h3a8 8 0 0 1 8 8 M7 8h9 M7 12h6",
  library: "M4 3h4v18H4z M10 3h4v18h-4z M16 4l4-1 4 17-4 1z",
  folder:
    "M3 7V5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  tools: "M3 7h18 M3 17h18 M7 4v6 M17 14v6",
  copy: "M9 9h12v12H9z M15 5V3H3v12h2",
  close: "M6 6l12 12 M18 6 6 18",
  menu: "M4 6h16 M4 12h16 M4 18h16",
  chevron: "m9 5 7 7-7 7",
  back: "m14 5-7 7 7 7 M7 12h14",
  plus: "M12 5v14 M5 12h14",
  check: "m5 12 4 4L19 6",
  logout: "M9 3H4v18h5 M14 8l5 4-5 4 M8 12h11",
  download: "M12 3v12 m-5-5 5 5 5-5 M4 16v5h16v-5",
  trash: "M3 6h18 M9 6V3h6v3 M5 6l1 15h12l1-15 M10 10v7 M14 10v7",
};
export default function Icon({
  name,
  style,
}: {
  name: string;
  style?: CSSProperties;
}) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="18"
      height="18"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style={style}
    >
      <path d={paths[name] || paths.source} />
    </svg>
  );
}
