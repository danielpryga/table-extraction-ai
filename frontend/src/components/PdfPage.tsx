import * as pdfjs from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { useEffect, useRef, useState } from "react";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;

/** Renders one page of the original PDF with PDF.js, scaled to fill its (aspect-ratio) container. */
export function PdfPage({ url, pageIndex }: { url: string; pageIndex: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const task = pdfjs.getDocument({ url });
    (async () => {
      try {
        const doc = await task.promise;
        const page = await doc.getPage(pageIndex + 1);
        const cssWidth = box.current?.clientWidth ?? 800;
        const base = page.getViewport({ scale: 1 });
        const viewport = page.getViewport({
          scale: (cssWidth / base.width) * (window.devicePixelRatio || 1),
        });
        const c = canvas.current;
        if (!c || cancelled) return;
        c.width = viewport.width;
        c.height = viewport.height;
        await page.render({ canvas: c, viewport }).promise;
      } catch (e) {
        if (!cancelled) setErr(e instanceof Error ? e.message : "Could not render PDF");
      }
    })();
    return () => {
      cancelled = true;
      void task.destroy();
    };
  }, [url, pageIndex]);

  return (
    <div ref={box} className="absolute inset-0">
      <canvas ref={canvas} className="size-full" aria-label="PDF page rendered with PDF.js" />
      {err && (
        <p role="alert" className="absolute inset-x-0 top-2 text-center text-[12px] text-bad">
          {err}
        </p>
      )}
    </div>
  );
}
