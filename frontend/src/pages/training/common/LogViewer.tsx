import { useEffect, useRef, useState } from "react"

/**
 * Log de un trabajo plegable; se pide al abrirlo y, si el trabajo sigue en
 * marcha, cada ``intervalMs``.
 */
export function LogViewer({
  load,
  active,
  sourceKey,
  intervalMs = 5000,
  label = "Log",
}: {
  load: () => Promise<string[]>
  active: boolean
  /** Cambia al cambiar de trabajo: se vacía y se vuelve a pedir. */
  sourceKey: string
  intervalMs?: number
  label?: string
}) {
  const [open, setOpen] = useState(false)
  const [lines, setLines] = useState<string[] | null>(null)
  const loadRef = useRef(load)
  loadRef.current = load

  useEffect(() => setLines(null), [sourceKey])

  useEffect(() => {
    if (!open) return
    let alive = true
    const fetchLines = () =>
      loadRef.current()
        .then((l) => alive && setLines(l))
        .catch(() => alive && setLines((prev) => prev ?? []))
    void fetchLines()
    const timer = active ? window.setInterval(fetchLines, intervalMs) : undefined
    return () => {
      alive = false
      if (timer) window.clearInterval(timer)
    }
  }, [open, active, sourceKey, intervalMs])

  return (
    <details onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary className="cursor-pointer text-xs text-muted-foreground">
        {label}
        {lines ? ` (${lines.length} líneas)` : ""}
      </summary>
      <pre className="mt-2 max-h-80 overflow-auto whitespace-pre-wrap rounded-md bg-black/40 p-2 text-[11px] leading-tight" data-testid="log-viewer">
        {lines === null ? "Cargando…" : lines.length ? lines.join("\n") : "Sin líneas todavía."}
      </pre>
    </details>
  )
}
