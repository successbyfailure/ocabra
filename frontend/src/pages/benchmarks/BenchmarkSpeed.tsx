import { useEffect, useMemo, useState } from "react"
import { api } from "@/api/client"
import type { BenchmarkRun } from "@/types"
import { latestSpeedRows, speedObservations } from "./speedHistory"

const FIELD = "block w-full min-w-32 rounded-md border border-border bg-background px-2 py-1.5 text-sm"
const CONCURRENCIES = [1, 2, 3, 4]
const BATCH_METRICS = {
  batch_elapsed_s: { label: "Tiempo total del lote", unit: "s" },
  batch_output_tok_s: { label: "Rendimiento del lote", unit: "tok/s" },
  batch_tokens_s: { label: "Tokens de embeddings del lote", unit: "tok/s" },
  batch_items_s: { label: "Vectores del lote", unit: "vec/s" },
  request_time_s: { label: "Suma de latencias", unit: "s" },
  ttft_s_short_p50: { label: "Primer token · entrada corta (p50)", unit: "s" },
  ttft_s_long_p50: { label: "Primer token · entrada larga (p50)", unit: "s" },
} as const satisfies Record<string, { label: string; unit: string }>
type BatchMetric = keyof typeof BATCH_METRICS

const FILTERS = [
  ["model", "Modelo", "Todos los modelos"],
  ["host", "Host", "Todos los hosts"],
  ["hardware", "Hardware", "Todo el hardware"],
  ["backend", "Backend", "Todos los backends"],
  ["suite", "Prueba", "Todas las pruebas"],
] as const

function format(value: number | null | undefined, unit: string): string {
  return value == null ? "—" : `${value.toLocaleString(undefined, { maximumFractionDigits: 2 })} ${unit}`
}

export function BenchmarkSpeed() {
  const [runs, setRuns] = useState<BenchmarkRun[]>([])
  const [offset, setOffset] = useState(0)
  const [more, setMore] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")
  const [retry, setRetry] = useState(0)
  const [filters, setFilters] = useState({ model: "", host: "", hardware: "", backend: "", suite: "" })
  const [metric, setMetric] = useState<BatchMetric>("batch_elapsed_s")
  const [history, setHistory] = useState(false)
  const [source, setSource] = useState<"dedicated" | "embeddings" | "observed">("dedicated")
  const chooseSource = (value: "dedicated" | "embeddings" | "observed") => {
    setSource(value)
    setFilters({ model: "", host: "", hardware: "", backend: "", suite: "" })
  }

  useEffect(() => {
    let cancelled = false
    api.benchmarks.speed(offset).then(page => {
      if (cancelled) return
      setRuns(current => offset ? [...current, ...page.runs] : page.runs)
      setMore(page.hasMore)
    }).catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : "No se pudo cargar el histórico")
    }).finally(() => {
      if (!cancelled) setLoading(false)
    })
    return () => { cancelled = true }
  }, [offset, retry])

  const measurements = useMemo(() => speedObservations(runs), [runs])
  const sourceRows = measurements.filter(row => source === "dedicated" ? row.suite === "Velocidad"
    : source === "embeddings" ? row.suite === "Embeddings" : !["Velocidad", "Embeddings"].includes(row.suite))
  const matched = sourceRows.filter(row => FILTERS.every(([key]) => !filters[key] || row[key] === filters[key]))
  const rows = history ? matched : latestSpeedRows(matched)
  const selectedMetric = BATCH_METRICS[metric]
  return (
    <section className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="space-y-3 border-b border-border p-4">
        <div>
          <h2 className="font-medium">Velocidad por hardware y backend</h2>
          <p className="mt-1 text-xs text-muted-foreground">Compara primero mediciones hechas con el mismo protocolo. Las observaciones de otras pruebas se mantienen separadas como contexto.</p>
        </div>
        <div className="inline-flex rounded-lg border border-border bg-background p-1" role="tablist" aria-label="Origen de la medición">
          <button type="button" role="tab" aria-selected={source === "dedicated"} onClick={() => chooseSource("dedicated")} className={`rounded-md px-3 py-1.5 text-xs ${source === "dedicated" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}>Prueba dedicada</button>
          <button type="button" role="tab" aria-selected={source === "embeddings"} onClick={() => chooseSource("embeddings")} className={`rounded-md px-3 py-1.5 text-xs ${source === "embeddings" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}>Embeddings</button>
          <button type="button" role="tab" aria-selected={source === "observed"} onClick={() => chooseSource("observed")} className={`rounded-md px-3 py-1.5 text-xs ${source === "observed" ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}>Observado en otras pruebas</button>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          {FILTERS.map(([key, label, placeholder]) => (
            <label key={key} className="space-y-1 text-xs text-muted-foreground">
              <span>{label}</span>
              <select className={FIELD} value={filters[key]} onChange={event => setFilters({ ...filters, [key]: event.target.value })}>
                <option value="">{placeholder}</option>
                {Array.from(new Set(sourceRows.map(row => row[key]))).sort((a, b) => a.localeCompare(b)).map(value => (
                  <option key={value} value={value}>{value}</option>
                ))}
              </select>
            </label>
          ))}
          {source !== "observed" && <label className="space-y-1 text-xs text-muted-foreground">
            <span>Métrica del lote</span>
            <select className={FIELD} value={metric} onChange={event => setMetric(event.target.value as BatchMetric)}>
              {Object.entries(BATCH_METRICS).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}
            </select>
          </label>}
          <label className="inline-flex items-center gap-2 py-1.5 text-xs text-muted-foreground">
            <input type="checkbox" checked={history} onChange={event => setHistory(event.target.checked)} /> Ver todos los intentos
          </label>
        </div>
      </div>

      {rows.length > 0 && <div className="overflow-x-auto">
        <table className="w-full min-w-[920px] text-left text-xs">
          <thead className="bg-muted/30 text-muted-foreground">
            <tr>
              <th scope="col" className="p-3">Modelo</th>
              <th scope="col" className="p-3">Hardware</th>
              <th scope="col" className="p-3">Backend</th>
              <th scope="col" className="p-3">Host</th>
              <th scope="col" className="p-3">Prueba</th>
              <th scope="col" className="p-3 text-right">{source === "embeddings" ? "Embeddings" : "Generación"}</th>
              {source !== "observed" && CONCURRENCIES.map(n => <th key={n} scope="col" className="p-3 text-right" title={selectedMetric.label}>×{n}</th>)}
            </tr>
          </thead>
          <tbody>{rows.map(row => {
            const { model, software, node, provider } = row.attempt.environment
            return (
              <tr key={row.key} className="border-t border-border align-top">
                <th scope="row" className="p-3 font-normal">
                  <details>
                    <summary className="cursor-pointer font-mono font-medium">{row.model}</summary>
                    <div className="mt-2 space-y-1 text-muted-foreground">
                      <div>{new Date(row.attempt.startedAt).toLocaleString()}</div>
                      {row.model !== row.profile && <div>{row.profile}</div>}
                      {node?.cloud?.gpuTypeId && <div>{node.cloud.gpuTypeId} · {node.cloud.cloudType ?? "RunPod"}</div>}
                      {provider?.host && <div>{provider.host}</div>}
                      {!!model?.runtimePresets?.length && <div>Preset {model.runtimePresets.join(", ")}</div>}
                      {!!model?.effectiveContexts?.length && <div>Contexto {model.effectiveContexts.map(n => n.toLocaleString()).join(", ")}</div>}
                      {software?.backends?.map((backend, index) => <div key={index}>{backend.type} {backend.installedVersion ?? backend.sourceCommit?.slice(0, 12) ?? backend.gitRef ?? backend.ociDigest?.slice(0, 19)}</div>)}
                      {software?.ocabra && <div>oCabra {software.ocabra}</div>}
                    </div>
                  </details>
                </th>
                <td className="p-3">{row.hardware}</td>
                <td className="p-3">{row.backend}</td>
                <td className="p-3">{row.host}</td>
                <td className="p-3">{row.suite}</td>
                <td className="p-3 text-right tabular-nums">{format(row.generation, "tok/s")}</td>
                {source !== "observed" && CONCURRENCIES.map(n => <td key={n} className="p-3 text-right tabular-nums">{format(row.batches[n]?.[metric], selectedMetric.unit)}</td>)}
              </tr>
            )
          })}</tbody>
        </table>
      </div>}
      {!!measurements.length && <p className="border-t border-border px-4 py-3 text-xs text-muted-foreground">
        {source === "observed" ? "Estas tasas se recogieron durante Corrala o Escriba: sirven como referencia, pero no son directamente equivalentes a la prueba dedicada." : "×1–×4 mide tiempo total y rendimiento del lote con concurrencia controlada."}
      </p>}

      {(loading || error || !rows.length || more) && <div className="space-y-2 border-t border-border p-4 text-sm text-muted-foreground">
        {loading && <p role="status">Cargando mediciones…</p>}
        {error && <><p role="alert">{error}</p><button type="button" className="underline" onClick={() => {
          setError(""); setLoading(true); setRetry(value => value + 1)
        }}>Reintentar</button></>}
        {!loading && !error && !rows.length && <p>No hay mediciones para estos filtros.</p>}
        {more && !error && <button type="button" disabled={loading} className="rounded-md border border-border px-3 py-1.5 disabled:opacity-50" onClick={() => {
          setLoading(true); setOffset(runs.length)
        }}>Cargar más mediciones</button>}
      </div>}
    </section>
  )
}
