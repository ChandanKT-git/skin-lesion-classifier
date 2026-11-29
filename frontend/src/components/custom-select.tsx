"use client";

import { KeyboardEvent, useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export type SelectOption = {
  value: string;
  label: string;
  badge?: string;
  detail?: string;
  disabled?: boolean;
  tone?: "default" | "danger" | "warn" | "success";
};

type CustomSelectProps = {
  id?: string;
  name?: string;
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  ariaLabel?: string;
  compact?: boolean;
  direction?: "down" | "up" | "auto";
};

export function CustomSelect({
  id,
  name,
  value,
  options,
  onChange,
  placeholder = "Select…",
  ariaLabel,
  compact = false,
  direction = "auto",
}: CustomSelectProps) {
  const generatedId = useId();
  const selectId = id ?? generatedId;
  const listboxId = `${selectId}-listbox`;
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(direction === "up");
  const containerRef = useRef<HTMLDivElement>(null);

  const selected = options.find((opt) => opt.value === value) ?? options[0];

  function toggleOpen() {
    if (!open) {
      if (direction === "up") {
        setOpenUp(true);
      } else if (direction === "down") {
        setOpenUp(false);
      } else if (containerRef.current && typeof window !== "undefined") {
        const rect = containerRef.current.getBoundingClientRect();
        const spaceBelow = window.innerHeight - rect.bottom;
        setOpenUp(spaceBelow < 260 && rect.top > spaceBelow);
      }
    }
    setOpen((prev) => !prev);
  }

  useEffect(() => {
    if (!open) return;
    function handlePointerDown(event: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handlePointerDown);
    return () => document.removeEventListener("mousedown", handlePointerDown);
  }, [open]);

  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "Escape") {
      setOpen(false);
      return;
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) {
        setOpen(true);
        return;
      }
      const enabled = options.filter((opt) => !opt.disabled);
      if (!enabled.length) return;
      const currentIdx = enabled.findIndex((opt) => opt.value === value);
      const nextIdx =
        event.key === "ArrowDown"
          ? (currentIdx + 1) % enabled.length
          : (currentIdx - 1 + enabled.length) % enabled.length;
      onChange(enabled[nextIdx].value);
    }
  }

  return (
    <div
      ref={containerRef}
      className={`ws-cselect${open ? " is-open" : ""}${openUp ? " is-up" : ""}${compact ? " is-compact" : ""}`}
    >
      {name && <input type="hidden" name={name} value={value} />}
      <button
        id={selectId}
        type="button"
        className="ws-cselect-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listboxId}
        aria-label={ariaLabel}
        onClick={toggleOpen}
        onKeyDown={handleKeyDown}
      >
        <span className="ws-cselect-value">
          {selected?.tone && selected.tone !== "default" && (
            <i className={`ws-cselect-dot is-${selected.tone}`} aria-hidden="true" />
          )}
          <span className="ws-cselect-text">{selected ? selected.label : placeholder}</span>
          {selected?.badge && <code className="ws-cselect-badge">{selected.badge}</code>}
        </span>
        <ChevronDown size={15} className="ws-cselect-chevron" aria-hidden="true" />
      </button>

      {open && (
        <ul
          id={listboxId}
          role="listbox"
          className="ws-cselect-menu"
          aria-labelledby={selectId}
        >
          {options.map((option) => {
            const isSelected = option.value === value;
            return (
              <li
                key={option.value || "__empty__"}
                role="option"
                aria-selected={isSelected}
                aria-disabled={option.disabled}
                className={`ws-cselect-option${isSelected ? " is-selected" : ""}${option.disabled ? " is-disabled" : ""}`}
                onClick={() => {
                  if (option.disabled) return;
                  onChange(option.value);
                  setOpen(false);
                }}
              >
                <div className="ws-cselect-opt-main">
                  {option.tone && option.tone !== "default" && (
                    <i className={`ws-cselect-dot is-${option.tone}`} aria-hidden="true" />
                  )}
                  <div className="ws-cselect-opt-copy">
                    <span>{option.label}</span>
                    {option.detail && <small>{option.detail}</small>}
                  </div>
                </div>
                <div className="ws-cselect-opt-right">
                  {option.badge && <code className="ws-cselect-badge">{option.badge}</code>}
                  {isSelected && <Check size={14} className="ws-cselect-check" aria-hidden="true" />}
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
