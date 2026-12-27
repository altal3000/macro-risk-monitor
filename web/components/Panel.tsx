"use client";

import { useEffect, useRef, type ReactNode } from "react";

// Details open over the dashboard, so the page itself stays compact
export default function Panel({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (!ref.current?.open) ref.current?.showModal();
  }, []);
  const close = () => ref.current?.close();

  return (
    <dialog ref={ref} className="panel" aria-label={title} onClose={onClose} onClick={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div className="content">
        <div className="bar">
          <h2>{title}</h2>
          <button className="icon" onClick={close} aria-label="Close">
            <svg width={14} height={14} viewBox="0 0 14 14" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" aria-hidden="true"><path d="M2 2l10 10M12 2L2 12" /></svg>
          </button>
        </div>
        <div className="body">{children}</div>
      </div>
    </dialog>
  );
}
