import { useEffect, useState } from "react"
import { ArrowRight, Repeat } from "lucide-react"
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { api } from "@/api/client"
import type { ModelChurnStats } from "@/api/stats"
import { SectionCard } from "@/components/common/SectionCard"

interface Props {
  from: string
  to: string
}

// Validated (dataviz validator, dark surface): blue = loads, amber = evictions.
const LOADS = "#3b82f6"
const EVICTIONS = "#d97706"

const REASONS: Record<string, string> = {
  vram_pressure: "Presión de VRAM (otro modelo necesitaba sitio)",
  pressure: "Presión de VRAM (cargar whisper/servicio)",
  background_make_room: "Hueco para un trabajo de fondo",
  idle: "Inactivo (tiempo de espera)",
  manual: "A mano",
  vision_release: "Liberar el proyector de visión",
  busy_timeout: "Petición colgada",
  preferred_gpu_replacement: "Vuelta a su GPU preferida",
  runtime_context_switch: "Cambio de preset de contexto",
  runtime_context_downgrade: "Bajada de contexto",
  vram_arbiter_busy: "Árbitro de VRAM ocupado",
}

function n(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined) return "—"
  return value.toLocaleString("es-ES", { maximumFractionDigits: digits, minimumFractionDigits: digits })
}

function duration(seconds: number | null | undefined): string {
  if (!seconds) return "0 s"
  if (seconds < 120) return `${Math.round(seconds)} s`
  if (seconds < 7200) return `${Math.round(seconds / 60)} min`
  return `${(seconds / 3600).toFixed(1)} h`
}

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg border border-border bg-muted/20 p-3">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="mt-1 text-xl font-semibold">{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-muted-foreground">{hint}</div>}
    </div>
  )
}

/**
 * Estadísticas → Cargas: cuántas veces se cargan y se expulsan los modelos,
 * cuánto cuesta (tiempo, GB) y si compensa (peticiones servidas por carga).
 */
export function ModelChurnPanel({ from, to }: Props) {
  const [data, setData] = useState<ModelChurnStats | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setError(null)
    api
      .modelChurn({ from, to })
      .then((d) => active && setData(d))
      .catch((e) => active && setError(e instanceof Error ? e.message : String(e)))
    return () => {
      active = false
    }
  }, [from, to])

  if (error) return <p className="text-sm text-destructive">{error}</p>
  if (!data) return <div className="h-56 animate-pulse rounded-lg bg-muted" />

  const t = data.totals
  const series = data.series.map((s) => ({
    ...s,
    label:
      data.bucket === "hour"
        ? new Date(s.t).toLocaleString("es-ES", { day: "2-digit", hour: "2-digit", minute: "2-digit" })
        : new Date(s.t).toLocaleDateString("es-ES", { day: "2-digit", month: "2-digit" }),
  }))

  return (
    <div className="space-y-4" data-testid="model-churn-panel">
      <SectionCard
        icon={Repeat}
        title="Cargas y expulsiones de modelos"
        description={`Cada carga cuesta tiempo y lectura de disco; un intercambio es un modelo expulsado que vuelve a cargarse en menos de ${data.swapWindowMin} min (señal de que dos modelos se pelean por la misma tarjeta).`}
      >
        <div className="grid gap-3 sm:grid-cols-3 xl:grid-cols-5">
          <Tile
            label="Cargas"
            value={n(t.loads)}
            hint={`${n(t.failedLoads)} fallidas · ${n(t.rejectedLoads)} sin sitio`}
          />
          <Tile label="Tiempo cargando" value={duration(t.loadSeconds)} />
          <Tile label="Pesos cargados" value={`${n(t.weightsGb, 1)} GB`} hint={`${n(t.diskReadGb, 1)} GB leídos de disco`} />
          <Tile label="Expulsiones" value={n(t.evictions)} hint={`${n(t.unloads)} descargas en total`} />
          <Tile
            label="Intercambios"
            value={n(t.swaps)}
            hint={`Peticiones por carga: ${n(t.avgRequestsPerLoad, 1)} · ${n(t.shortStays)} estancias < ${Math.round(data.shortResidencyS / 60)} min`}
          />
        </div>
        {series.length > 0 && (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={series} barGap={2} barCategoryGap="20%">
                <CartesianGrid vertical={false} stroke="#334155" strokeOpacity={0.4} />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} tickLine={false} />
                <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={11} tickLine={false} width={32} />
                <Tooltip
                  cursor={{ fill: "#94a3b8", fillOpacity: 0.08 }}
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="loads" name="Cargas" fill={LOADS} radius={[4, 4, 0, 0]} />
                <Bar dataKey="evictions" name="Expulsiones" fill={EVICTIONS} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </SectionCard>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="rounded-lg border border-border bg-card p-3">
          <h3 className="mb-2 text-sm font-semibold text-muted-foreground">Quién expulsa a quién</h3>
          {data.pairs.length === 0 ? (
            <p className="text-sm text-muted-foreground">Ninguna expulsión en el periodo.</p>
          ) : (
            <ul className="space-y-1 text-sm">
              {data.pairs.map((p) => (
                <li key={`${p.by}-${p.victim}`} className="flex items-center gap-2">
                  <span className="truncate font-mono text-xs">{p.by}</span>
                  <ArrowRight size={12} className="shrink-0 text-muted-foreground" />
                  <span className="truncate font-mono text-xs">{p.victim}</span>
                  <span className="ml-auto font-semibold">{p.count}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
        <section className="rounded-lg border border-border bg-card p-3">
          <h3 className="mb-2 text-sm font-semibold text-muted-foreground">Motivos de las descargas</h3>
          {data.unloadReasons.length === 0 ? (
            <p className="text-sm text-muted-foreground">Ninguna descarga en el periodo.</p>
          ) : (
            <ul className="space-y-1 text-sm">
              {data.unloadReasons.map((r) => (
                <li key={r.reason} className="flex items-center gap-2">
                  <span className="truncate" title={r.reason}>
                    {REASONS[r.reason] ?? r.reason}
                  </span>
                  <span className="ml-auto font-semibold">{r.count}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      <section className="overflow-x-auto rounded-lg border border-border bg-card p-3">
        <h3 className="mb-2 text-sm font-semibold text-muted-foreground">Por modelo</h3>
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-muted-foreground">
            <tr>
              <th className="py-1 pr-3 font-medium">Modelo</th>
              <th className="py-1 pr-3 text-right font-medium">Cargas</th>
              <th className="py-1 pr-3 text-right font-medium">Tiempo cargando</th>
              <th className="py-1 pr-3 text-right font-medium">GB cargados</th>
              <th className="py-1 pr-3 text-right font-medium">Expulsado</th>
              <th className="py-1 pr-3 text-right font-medium">Expulsó</th>
              <th className="py-1 pr-3 text-right font-medium">Intercambios</th>
              <th className="py-1 pr-3 text-right font-medium">Peticiones/carga</th>
              <th className="py-1 text-right font-medium">Estancia media</th>
            </tr>
          </thead>
          <tbody>
            {data.models.map((m) => (
              <tr key={m.model} className="border-t border-border/60">
                <td className="py-1.5 pr-3 font-mono text-xs">{m.model}</td>
                <td className="py-1.5 pr-3 text-right">
                  {n(m.loads)}
                  {m.failedLoads + m.rejectedLoads > 0 && (
                    <span className="text-xs text-muted-foreground"> (+{m.failedLoads + m.rejectedLoads} ✗)</span>
                  )}
                </td>
                <td className="py-1.5 pr-3 text-right">{duration(m.loadSeconds)}</td>
                <td className="py-1.5 pr-3 text-right">{n(m.weightsGb, 1)}</td>
                <td className="py-1.5 pr-3 text-right">{n(m.evicted)}</td>
                <td className="py-1.5 pr-3 text-right">{n(m.evictedOthers)}</td>
                <td className="py-1.5 pr-3 text-right">{n(m.swaps)}</td>
                <td className="py-1.5 pr-3 text-right">{n(m.avgRequestsPerLoad, 1)}</td>
                <td className="py-1.5 text-right">
                  {m.avgResidencyMin === null ? "—" : `${n(m.avgResidencyMin, 0)} min`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}
