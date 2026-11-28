import type { ReactNode } from "react";

interface WindowProps {
  title: string;
  children: ReactNode;
  id?: string;
  className?: string;
  tone?: "default" | "alert";
}

/** Retro window frame: two dots and a filename in the title bar. */
export function Window({ title, children, id, className = "", tone = "default" }: WindowProps) {
  return (
    <section id={id} className={`window window--${tone} ${className}`} aria-label={title}>
      <header className="window__bar">
        <span className="window__dots" aria-hidden="true">
          <span />
          <span />
        </span>
        <h2 className="window__title">{title}</h2>
      </header>
      <div className="window__body">{children}</div>
    </section>
  );
}
