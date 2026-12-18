import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

export default function FieldHelp({ text }: { text: string }) {
  const [hover, setHover] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [focused, setFocused] = useState(false);
  const [position, setPosition] = useState({ left: 16, top: 16, width: 260 });
  const button = useRef<HTMLButtonElement>(null);
  const tooltip = useRef<HTMLSpanElement>(null);
  const id = useId();
  const open = hover || pinned || focused;
  function close() {
    setHover(false);
    setPinned(false);
    setFocused(false);
  }
  useLayoutEffect(() => {
    if (!open) return;
    function place() {
      if (!button.current) return;
      const rect = button.current.getBoundingClientRect();
      const width = Math.min(280, window.innerWidth - 32);
      const height = tooltip.current?.offsetHeight || 90;
      setPosition({
        left: Math.max(
          16,
          Math.min(rect.left - 12, window.innerWidth - width - 16),
        ),
        top:
          rect.top > height + 16
            ? rect.top - height - 8
            : Math.min(rect.bottom + 8, window.innerHeight - height - 16),
        width,
      });
    }
    place();
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
    };
  }, [open, text]);
  useEffect(() => {
    if (!open) return;
    function outside(e: PointerEvent) {
      if (
        !button.current?.contains(e.target as Node) &&
        !tooltip.current?.contains(e.target as Node)
      )
        close();
    }
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.stopPropagation();
        close();
      }
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", key, true);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", key, true);
    };
  }, [open]);
  return (
    <span
      className="field-help"
      onPointerEnter={(e) => {
        if (e.pointerType === "mouse") setHover(true);
      }}
      onPointerLeave={() => setHover(false)}
    >
      <button
        ref={button}
        type="button"
        className="field-help__trigger"
        aria-label="Explain this option"
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onClick={() => setPinned(!pinned)}
        onFocus={(e) => {
          if (e.currentTarget.matches(":focus-visible")) setFocused(true);
        }}
        onBlur={() => {
          setFocused(false);
          setPinned(false);
          setHover(false);
        }}
      >
        ?
      </button>
      {open
        ? createPortal(
            <span
              ref={tooltip}
              id={id}
              className="field-help__text is-open"
              role="tooltip"
              style={{
                position: "fixed",
                left: position.left,
                top: position.top,
                bottom: "auto",
                right: "auto",
                width: position.width,
              }}
            >
              {text}
            </span>,
            document.body,
          )
        : null}
    </span>
  );
}
