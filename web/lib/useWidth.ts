import { type PointerEvent, type RefObject, useEffect, useRef, useState } from "react";

// Width and height of an element, so charts can be drawn at their real size
export function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new ResizeObserver(([entry]) => { setWidth(entry.contentRect.width); setHeight(entry.contentRect.height); });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return [ref, width, height] as const;
}

// On a phone a tapped reading stays after the finger lifts, and goes when another place is tapped
export function useReading(ref: RefObject<HTMLElement | null>, clear: () => void) {
  useEffect(() => {
    const outside = (e: globalThis.PointerEvent) => { if (!ref.current?.contains(e.target as Node)) clear(); };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  });
  return (e: PointerEvent) => { if (e.pointerType === "mouse") clear(); };
}

// Where the pointer is inside a chart, in the chart's own pixels. The page is enlarged on big screens, so screen pixels differ
export function pointerX(e: PointerEvent<SVGSVGElement>) {
  const box = e.currentTarget.getBoundingClientRect();
  return ((e.clientX - box.left) / box.width) * e.currentTarget.width.baseVal.value;
}
