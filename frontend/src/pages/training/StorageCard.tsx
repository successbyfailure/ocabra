import { useEffect, useState } from "react"
import { ChevronDown, ChevronRight, HardDrive, RefreshCw } from "lucide-react"
import { api } from "@/api/client"
import { formatBytes } from "@/lib/format"
import type { TrainingStorage } from "@/types"

/** Porcentaje 0–100 sin pasarse. */
function pct(part: number, whole: number): number {
  return whole > 0 ? Math.max(0, Math.min(100, (part / whole) * 100)) : 0
}

/**
 * «Espacio en disco»: cuánto queda en el disco de los entrenamientos y qué
 * ocupa cada cosa (LoRA, palabras de activación, grabaciones, recursos…),
 * con lo más grande primero. Plegado muestra solo el resumen.
 */
export function StorageCard() {
  const [data, setData] = useState<TrainingStorage | null>(null)
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)

  const load = async (refresh = false) => {
    setLoading(true)
    try {
      setData(await api.training.storage(refresh))
    } catch {
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void load()
  }, [])

  if (!data) return null
  const disk = data.disk
  const training = data.groups.reduce((a, g) => a + g.bytes, 0)
  const usedPct = disk ? pct(disk.used, disk.total) : 0
  const low = disk ? disk.free / disk.total < 0.05 : false
  return (
    <section className="rounded-xl border border-border bg-card shadow-sm" data-testid="training-storage">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="flex w-full flex-wrap items-center gap-3 px-4 py-3 text-left">
        <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${low ? "bg-red-500/15 text-red-300" : "bg-sky-500/15 text-sky-300"}`}>
          <HardDrive size={18} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-base font-semibold">Espacio en disco</span>
          <span className="block text-sm text-muted-foreground">
            {disk ? `${formatBytes(disk.free)} libres de ${formatBytes(disk.total)}` : "Disco desconocido"} · el entrenamiento ocupa {formatBytes(training)}
            {low ? " · queda poco sitio" : ""}
          </span>
        </span>
        {disk && (
          <span className="hidden w-48 sm:block" aria-hidden>
            <span className="flex h-2.5 overflow-hidden rounded bg-muted">
              <span className="bg-muted-foreground/50" style={{ width: `${usedPct - pct(training, disk.total)}%` }} />
              <span className="bg-sky-400" style={{ width: `${pct(training, disk.total)}%` }} />
            </span>
            <span className="mt-0.5 block text-right text-[11px] text-muted-foreground">{usedPct.toFixed(0)} % usado</span>
          </span>
        )}
        {open ? <ChevronDown size={16} className="text-muted-foreground" /> : <ChevronRight size={16} className="text-muted-foreground" />}
      </button>
      {open && (
        <div className="space-y-4 border-t border-border p-4">
          {data.groups.map((g) => (
            <div key={g.id} className="space-y-1.5">
              <h3 className="flex justify-between text-sm font-semibold">
                <span>{g.label}</span>
                <span className="tabular-nums">{formatBytes(g.bytes)}</span>
              </h3>
              <ul className="space-y-1.5">
                {[...g.items].sort((a, b) => b.bytes - a.bytes).map((item) => (
                  <li key={item.id} className="rounded-md border border-border px-3 py-2">
                    <div className="flex justify-between gap-2 text-sm">
                      <span>{item.label}</span>
                      <span className="shrink-0 tabular-nums text-muted-foreground">{formatBytes(item.bytes)}</span>
                    </div>
                    <div className="mt-1 h-1.5 overflow-hidden rounded bg-muted">
                      <div className="h-full bg-sky-400" style={{ width: `${pct(item.bytes, Math.max(1, training))}%` }} />
                    </div>
                    {item.children.length > 0 && (
                      <ul className="mt-1.5 grid gap-x-4 gap-y-0.5 text-xs text-muted-foreground sm:grid-cols-2">
                        {item.children.map((c) => (
                          <li key={c.label} className="flex justify-between gap-2">
                            <span className="truncate">{c.label}</span>
                            <span className="shrink-0 tabular-nums">{formatBytes(c.bytes)}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Medido {new Date(data.measured_at * 1000).toLocaleTimeString()}. Las barras son la parte de lo que ocupa el entrenamiento.</span>
            <button type="button" disabled={loading} onClick={() => void load(true)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 hover:bg-muted disabled:opacity-50">
              <RefreshCw size={12} className={loading ? "animate-spin" : undefined} /> Medir otra vez
            </button>
          </div>
        </div>
      )}
    </section>
  )
}
