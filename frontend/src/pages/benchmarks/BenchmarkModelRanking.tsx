import { useMemo, useState, type ReactNode } from "react"
import { ArrowDownWideNarrow, Cpu, GitCompare, Info, SlidersHorizontal, Table2, Trophy } from "lucide-react"
import {
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts"
import type { BenchmarkRun } from "@/types"
import {
  BENCHMARK_TOOLTIP_STYLE,
  BENCHMARK_TOOLTIP_WRAPPER_STYLE,
} from "./chartStyles"
import {
  backendComparison,
  backendOrder,
  buildModelRanking,
  DEFAULT_CUSTOM_WEIGHTS,
  DIMENSION_HELP,
  DIMENSION_LABELS,
  MIN_DIMENSIONS,
  normalizeWeights,
  QUALITY_DIMENSIONS,
  RANKING_PROFILES,
  rankingFilterOptions,
  type ModelRankingRow,
  type RankingCell,
  type RankingDimension,
  type RankingFactor,
  type RankingProfileId,
  type RankingWeights,
} from "./modelRanking"

const FACTOR_LABELS: Record<RankingFactor, string> = { ...DIMENSION_LABELS, speed: "Velocidad" }

/**
 * Backend colours: the first three slots of the validated categorical palette
 * (dark steps, checked all-pairs against the card surface). A scatter carries
 * at most three hues; anything else folds into the neutral "otro".
 */
export const BACKEND_COLORS: Record<string, string> = {
  llamacpp_mks: "#3987e5",
  llama_cpp: "#d95926",
  ollama: "#199e70",
}
const OTHER_BACKEND_COLOR = "hsl(var(--muted-foreground))"

export function backendColor(backend: string): string {
  return BACKEND_COLORS[backend] ?? OTHER_BACKEND_COLOR
}

type SortKey = "score" | RankingDimension | "speed" | "coverage"

/** Rows not beaten on both quality (measured mean) and speed by another one. */
export function paretoIds(rows: ModelRankingRow[]): Set<string> {
  const candidates = rows.filter((row) => row.eligible && row.speedTokS !== null)
  return new Set(candidates.filter((row) => !candidates.some((other) => (
    other.id !== row.id
    && other.measuredQuality >= row.measuredQuality
    && (other.speedTokS ?? 0) >= (row.speedTokS ?? 0)
    && (other.measuredQuality > row.measuredQuality || (other.speedTokS ?? 0) > (row.speedTokS ?? 0))
  ))).map((row) => row.id))
}

/** Scatter points: the model name, plus the backend when the model has more than one. */
export function scatterPointRows(rows: ModelRankingRow[]) {
  const counts = new Map<string, number>()
  rows.forEach((row) => counts.set(row.model, (counts.get(row.model) ?? 0) + 1))
  return rows.map((row) => ({
    ...row,
    pointLabel: (counts.get(row.model) ?? 0) > 1 ? `${row.model} · ${row.backend}` : row.model,
  }))
}

function dateLabel(value: string): string {
  return new Date(value).toLocaleDateString("es-ES", { day: "2-digit", month: "2-digit" })
}

function cellTitle(cell: RankingCell): string {
  return [
    `${DIMENSION_LABELS[cell.dimension]} · ${cell.metric}: ${cell.label}`,
    ...cell.detail,
    `${dateLabel(cell.createdAt)} · ${cell.node ?? "hub"} · ${cell.hardware}`,
    `oCabra ${cell.version} · ejecución ${cell.runId.slice(0, 8)}`,
    cell.newerWithoutScore ? `Hay una ejecución más reciente (${dateLabel(cell.newerWithoutScore)}) que no dio nota: se muestra esta.` : null,
  ].filter(Boolean).join("\n")
}

/** Background for a cell: one hue, darker the better within its column. */
function heat(value: number, min: number, max: number): string {
  if (max - min < 1e-9) return "hsl(var(--primary) / 0.22)"
  const t = (value - min) / (max - min)
  return `hsl(var(--primary) / ${(0.06 + t * 0.6).toFixed(2)})`
}

function BackendBadge({ backend }: { backend: string }) {
  return (
    <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
      <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: backendColor(backend) }} />
      {backend}
    </span>
  )
}

function Section({ icon, title, subtitle, children, actions }: {
  icon: ReactNode
  title: string
  subtitle?: string
  children: ReactNode
  actions?: ReactNode
}) {
  return (
    <div className="rounded-lg border border-border bg-background p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-1.5 text-sm font-medium">{icon} {title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-muted-foreground">{subtitle}</p>}
        </div>
        {actions}
      </div>
      <div className="mt-3">{children}</div>
    </div>
  )
}

function ScoreBreakdown({ row, weights }: { row: ModelRankingRow; weights: RankingWeights }) {
  const normalized = normalizeWeights(weights)
  return (
    <div className="grid gap-x-6 gap-y-1 text-[11px] sm:grid-cols-2 lg:grid-cols-3">
      {(Object.keys(FACTOR_LABELS) as RankingFactor[]).map((factor) => (
        <div key={factor} className="flex items-center justify-between gap-3">
          <span className="text-muted-foreground">{FACTOR_LABELS[factor]} · peso {(normalized[factor] * 100).toFixed(0)} %</span>
          <span className="font-mono">+{(row.contributions[factor] * 100).toFixed(1)}</span>
        </div>
      ))}
    </div>
  )
}

function RowDetail({ row, weights }: { row: ModelRankingRow; weights: RankingWeights }) {
  return (
    <div className="space-y-3 bg-muted/20 px-4 py-3">
      <div>
        <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Cómo sale la puntuación ({row.score.toFixed(1)})</p>
        <ScoreBreakdown row={row} weights={weights} />
      </div>
      <div>
        <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">De dónde sale cada prueba</p>
        <div className="grid gap-1 text-[11px]">
          {QUALITY_DIMENSIONS.map((dimension) => {
            const cell = row.cells[dimension]
            return (
              <div key={dimension} className="grid grid-cols-[90px_70px_minmax(0,1fr)] gap-2">
                <span className="text-muted-foreground">{DIMENSION_LABELS[dimension]}</span>
                <span className="font-mono">{cell?.label ?? "—"}</span>
                <span className="truncate text-muted-foreground">
                  {cell
                    ? `${dateLabel(cell.createdAt)} · ${cell.node ?? "hub"} · ${cell.hardware} · oCabra ${cell.version}${cell.detail.length ? ` · ${cell.detail.join(" · ")}` : ""}`
                    : "sin medir"}
                </span>
              </div>
            )
          })}
        </div>
      </div>
      {row.reliability < 99 && (
        <p className="text-[11px] text-amber-300">
          <Info size={12} className="mr-1 inline" />
          {(100 - row.reliability).toFixed(1)} % de las peticiones de sus pruebas fallaron.
        </p>
      )}
    </div>
  )
}

function MatrixTable({ rows, weights, selectedId, onSelect }: {
  rows: ModelRankingRow[]
  weights: RankingWeights
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const [sort, setSort] = useState<SortKey>("score")
  const ranges = useMemo(() => {
    const out = {} as Record<RankingDimension | "speed", [number, number]>
    QUALITY_DIMENSIONS.forEach((dimension) => {
      const values = rows.flatMap((row) => row.cells[dimension] ? [row.cells[dimension]!.quality] : [])
      out[dimension] = [Math.min(...values), Math.max(...values)]
    })
    const speeds = rows.flatMap((row) => row.speedTokS !== null ? [row.speedTokS] : [])
    out.speed = [Math.min(...speeds), Math.max(...speeds)]
    return out
  }, [rows])
  const sorted = useMemo(() => {
    const key = (row: ModelRankingRow): number => {
      if (sort === "score") return row.score
      if (sort === "speed") return row.speedTokS ?? -1
      if (sort === "coverage") return row.coverage
      return row.cells[sort]?.quality ?? -1
    }
    return [...rows].sort((left, right) => (
      Number(right.eligible) - Number(left.eligible) || key(right) - key(left) || right.score - left.score
    ))
  }, [rows, sort])
  const firstIneligible = sorted.findIndex((row) => !row.eligible)
  const header = (key: SortKey, label: string, help?: string, align = "text-right") => (
    <th className={`px-2 py-2 ${align}`} title={help}>
      <button type="button" onClick={() => setSort(key)} className={`inline-flex items-center gap-1 hover:text-foreground ${sort === key ? "text-foreground" : ""}`}>
        {label}{sort === key && <ArrowDownWideNarrow size={11} />}
      </button>
    </th>
  )

  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full min-w-[880px] text-left text-xs">
        <thead className="bg-muted/30 text-muted-foreground">
          <tr>
            <th className="w-8 px-2 py-2">#</th>
            <th className="px-2 py-2">Modelo</th>
            {header("score", "Puntuación", "Suma ponderada según el objetivo elegido; una prueba sin medir cuenta como 0.")}
            {QUALITY_DIMENSIONS.map((dimension) => header(dimension, DIMENSION_LABELS[dimension], DIMENSION_HELP[dimension], "text-center"))}
            {header("speed", "tok/s", "Tokens por segundo de generación en la batería de velocidad. Para históricos se usa Corrala o Escriba. Depende de la GPU donde se midió: mira el detalle.")}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row, index) => {
            const selected = selectedId === row.id
            return [
              index === firstIneligible && (
                <tr key={`${row.id}-sep`} className="border-t border-border bg-muted/10">
                  <td colSpan={QUALITY_DIMENSIONS.length + 4} className="px-2 py-1.5 text-[11px] text-muted-foreground">
                    Con menos de {MIN_DIMENSIONS} pruebas medidas: se muestran, pero no entran en la clasificación.
                  </td>
                </tr>
              ),
              <tr
                key={row.id}
                tabIndex={0}
                aria-selected={selected}
                onClick={() => onSelect(row.id)}
                onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(row.id) } }}
                className={`cursor-pointer border-t border-border/60 hover:bg-muted/30 focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary ${row.eligible ? "" : "opacity-60"} ${selected ? "bg-primary/10" : ""}`}
              >
                <td className="px-2 py-2 font-mono text-muted-foreground">{row.eligible ? index + 1 : "—"}</td>
                <td className="max-w-[260px] px-2 py-2">
                  <p className="truncate font-mono font-medium" title={row.model}>{row.model}</p>
                  <BackendBadge backend={row.backend} />
                  {row.quantizations.length > 0 && (
                    <span
                      className={`ml-1 font-mono text-[10px] ${row.quantizations.length > 1 ? "text-amber-300" : "text-muted-foreground"}`}
                      title={row.quantizations.length > 1 ? "Notas medidas con cuantizaciones distintas" : "Cuantización de los pesos medidos"}
                    >{row.quantizations.join(" / ")}</span>
                  )}
                </td>
                <td className="px-2 py-2 text-right">
                  <div className="flex items-center justify-end gap-2">
                    <div className="hidden h-1.5 w-16 overflow-hidden rounded-full bg-muted sm:block">
                      <div className="h-full rounded-full bg-primary" style={{ width: `${Math.max(0, Math.min(100, row.score))}%` }} />
                    </div>
                    <span className="w-9 font-mono font-semibold tabular-nums">{row.score.toFixed(1)}</span>
                  </div>
                </td>
                {QUALITY_DIMENSIONS.map((dimension) => {
                  const cell = row.cells[dimension]
                  const [min, max] = ranges[dimension]
                  return (
                    <td key={dimension} className="px-1 py-1 text-center">
                      {cell
                        ? <div title={cellTitle(cell)} className="relative rounded px-1.5 py-1.5 font-mono tabular-nums" style={{ background: heat(cell.quality, min, max) }}>{cell.label}{cell.newerWithoutScore && <span className="absolute right-1 top-0.5 text-[9px] text-amber-300" aria-label="nota anterior">●</span>}</div>
                        : row.outdated?.[dimension]
                          ? <div className="py-1.5 text-[10px] text-amber-300/80" title={`Medido con la versión ${row.outdated[dimension]!.measured} del benchmark; la vigente es la ${row.outdated[dimension]!.current} y las notas no se comparan. Vuelve a medirlo.`}>v. anterior</div>
                          : <div className="py-1.5 text-muted-foreground/50" title="Sin medir">—</div>}
                    </td>
                  )
                })}
                <td className="px-2 py-2 text-right font-mono tabular-nums" title={row.speedHardware ? `Medido en ${row.speedHardware}` : "Sin medida de velocidad"}>
                  {row.speedTokS !== null ? Math.round(row.speedTokS) : <span className="text-muted-foreground/50">—</span>}
                </td>
              </tr>,
              selected && (
                <tr key={`${row.id}-detail`} className="border-t border-border/40">
                  <td colSpan={QUALITY_DIMENSIONS.length + 4} className="p-0"><RowDetail row={row} weights={weights} /></td>
                </tr>
              ),
            ]
          })}
        </tbody>
      </table>
    </div>
  )
}

interface ScatterPoint extends ModelRankingRow {
  pointLabel: string
  x: number
  y: number
  showLabel: boolean
}

function ScatterTooltip({ active, payload }: { active?: boolean; payload?: Array<{ payload: ScatterPoint }> }) {
  const point = active ? payload?.[0]?.payload : undefined
  if (!point) return null
  return (
    <div style={BENCHMARK_TOOLTIP_STYLE} className="space-y-0.5 px-3 py-2 text-xs">
      <p className="font-mono font-medium">{point.model}</p>
      <BackendBadge backend={point.backend} />
      <p className="pt-1">Calidad media: <b>{point.x.toFixed(1)} %</b> ({point.dimensions.length}/{QUALITY_DIMENSIONS.length} pruebas)</p>
      <p>Velocidad: <b>{Math.round(point.y)} tok/s</b></p>
      {point.speedHardware && <p className="text-muted-foreground">en {point.speedHardware}</p>}
    </div>
  )
}

function QualitySpeedChart({ rows, pareto, selectedId, onSelect }: {
  rows: ModelRankingRow[]
  pareto: Set<string>
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const points: ScatterPoint[] = scatterPointRows(rows.filter((row) => row.eligible && row.speedTokS !== null)).map((row) => ({
    ...row,
    x: row.measuredQuality,
    y: row.speedTokS as number,
    // Etiquetas solo en la frontera y en el elegido: con todas, no se leía ninguna.
    showLabel: pareto.has(row.id) || row.id === selectedId,
  }))
  const backends = Array.from(new Set(points.map((point) => point.backend))).sort((left, right) => backendOrder(left) - backendOrder(right))
  const minX = Math.max(0, Math.floor((Math.min(100, ...points.map((point) => point.x)) - 5) / 10) * 10)
  if (points.length === 0) return <p className="py-10 text-center text-xs text-muted-foreground">Ningún modelo clasificado tiene medida de velocidad.</p>
  return (
    <>
      <div className="h-[380px]">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 20, right: 30, bottom: 30, left: 10 }}>
            <CartesianGrid stroke="hsl(var(--border) / 0.5)" />
            <XAxis type="number" dataKey="x" domain={[minX, 100]} unit="%" tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }} tickLine={false} axisLine={{ stroke: "hsl(var(--border))" }} label={{ value: "Calidad media en las pruebas medidas", position: "insideBottom", offset: -18, fill: "hsl(var(--muted-foreground))", fontSize: 11 }} />
            <YAxis type="number" dataKey="y" tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }} tickLine={false} axisLine={{ stroke: "hsl(var(--border))" }} label={{ value: "tok/s (decode)", angle: -90, position: "insideLeft", offset: 14, fill: "hsl(var(--muted-foreground))", fontSize: 11 }} />
            <ZAxis range={[90, 90]} />
            <Tooltip content={<ScatterTooltip />} wrapperStyle={BENCHMARK_TOOLTIP_WRAPPER_STYLE} cursor={false} />
            {backends.map((backend) => (
              <Scatter
                key={backend}
                name={backend}
                data={points.filter((point) => point.backend === backend)}
                fill={backendColor(backend)}
                stroke="hsl(var(--card))"
                strokeWidth={2}
                cursor="pointer"
                onClick={(point: unknown) => onSelect((point as ScatterPoint).id)}
                shape={(props: { cx?: number; cy?: number; payload?: ScatterPoint }) => {
                  const selected = props.payload?.id === selectedId
                  const dim = selectedId !== null && !selected
                  return (
                    <circle cx={props.cx} cy={props.cy} r={selected ? 8 : 6} fill={backendColor(backend)} fillOpacity={dim ? 0.3 : 1}
                      stroke={selected ? "hsl(var(--foreground))" : "hsl(var(--card))"} strokeWidth={2} />
                  )
                }}
              >
                <LabelList
                  dataKey="pointLabel"
                  content={(props: { x?: number | string; y?: number | string; value?: unknown; index?: number }) => {
                    const point = points.filter((item) => item.backend === backend)[props.index ?? -1]
                    if (!point?.showLabel) return null
                    // Cerca del borde derecho la etiqueta va a la izquierda del punto.
                    const flip = point.x > 85
                    return (
                      <text x={Number(props.x) + (flip ? -9 : 9)} y={Number(props.y) - 9} textAnchor={flip ? "end" : "start"} fontSize={10.5} fill="hsl(var(--foreground))"
                        stroke="hsl(var(--background))" strokeWidth={3} paintOrder="stroke" pointerEvents="none">
                        {String(props.value)}
                      </text>
                    )
                  }}
                />
              </Scatter>
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-border/60 pt-2 text-[11px] text-muted-foreground">
        {backends.map((backend) => <BackendBadge key={backend} backend={backend} />)}
        <span className="ml-auto">Con nombre: los que ningún otro supera en calidad y velocidad a la vez, y el seleccionado.</span>
      </div>
    </>
  )
}

function BackendComparison({ rows }: { rows: ModelRankingRow[] }) {
  const groups = backendComparison(rows)
  if (groups.length === 0) return <p className="py-6 text-center text-xs text-muted-foreground">Ningún modelo está medido con más de un backend.</p>
  const dimensions = QUALITY_DIMENSIONS.filter((dimension) => groups.some((group) => group.rows.filter((row) => row.cells[dimension]).length > 1))
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] text-left text-xs">
        <thead className="text-muted-foreground">
          <tr>
            <th className="px-2 py-1.5">Modelo</th>
            <th className="px-2 py-1.5">Backend</th>
            {dimensions.map((dimension) => <th key={dimension} className="px-2 py-1.5 text-center" title={DIMENSION_HELP[dimension]}>{DIMENSION_LABELS[dimension]}</th>)}
          </tr>
        </thead>
        <tbody>
          {groups.map((group) => group.rows.map((row, index) => (
            <tr key={row.id} className={index === 0 ? "border-t border-border" : ""}>
              <td className="px-2 py-1.5 font-mono">{index === 0 ? group.model : ""}</td>
              <td className="px-2 py-1.5"><BackendBadge backend={row.backend} /></td>
              {dimensions.map((dimension) => {
                const cell = row.cells[dimension]
                const values = group.rows.flatMap((item) => item.cells[dimension] ? [item.cells[dimension]!.quality] : [])
                const best = values.length > 1 && cell && cell.quality === Math.max(...values)
                const gap = values.length > 1 && cell ? Math.max(...values) - cell.quality : 0
                return (
                  <td key={dimension} className="px-2 py-1.5 text-center font-mono tabular-nums" title={cell ? cellTitle(cell) : "Sin medir"}>
                    {cell ? <span className={best ? "font-semibold text-foreground" : gap > 0.08 ? "text-amber-300" : "text-muted-foreground"}>{cell.label}</span> : <span className="text-muted-foreground/50">—</span>}
                  </td>
                )
              })}
            </tr>
          )))}
        </tbody>
      </table>
      <p className="mt-2 text-[11px] text-muted-foreground">En negrita, el mejor de cada modelo; en ámbar, a más de 8 puntos de él. IFEval tiene 50 casos (un caso son 2 puntos) y BFCL 400: diferencias de unos pocos puntos son ruido.</p>
    </div>
  )
}

export function BenchmarkModelRanking({ runs }: { runs: BenchmarkRun[] }) {
  const [profileId, setProfileId] = useState<RankingProfileId>("balanced")
  const [customWeights, setCustomWeights] = useState<RankingWeights>(DEFAULT_CUSTOM_WEIGHTS)
  const [ocabraVersion, setOcabraVersion] = useState("")
  const [hardware, setHardware] = useState("")
  const [backend, setBackend] = useState("")
  const [query, setQuery] = useState("")
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const options = useMemo(() => rankingFilterOptions(runs), [runs])
  const activeProfile = RANKING_PROFILES.find((profile) => profile.id === profileId)
  const weights = activeProfile?.weights ?? customWeights
  const allRows = useMemo(() => buildModelRanking(runs, weights, { ocabraVersion, hardware }), [hardware, ocabraVersion, runs, weights])
  const backends = useMemo(() => Array.from(new Set(allRows.map((row) => row.backend))).sort((left, right) => backendOrder(left) - backendOrder(right)), [allRows])
  const rows = allRows.filter((row) => (!backend || row.backend === backend) && (!query || row.model.toLowerCase().includes(query.toLowerCase())))
  const pareto = useMemo(() => paretoIds(rows), [rows])
  const eligible = rows.filter((row) => row.eligible)
  const leaders = QUALITY_DIMENSIONS.map((dimension) => {
    const best = [...rows].filter((row) => row.cells[dimension]).sort((left, right) => right.cells[dimension]!.quality - left.cells[dimension]!.quality)[0]
    return { dimension, row: best }
  })
  const fastest = [...eligible].filter((row) => row.speedTokS !== null).sort((left, right) => (right.speedTokS ?? 0) - (left.speedTokS ?? 0))[0]
  const toggleSelection = (id: string) => setSelectedId((current) => current === id ? null : id)
  const normalized = normalizeWeights(weights)

  if (allRows.length === 0 && options.versions.length === 0) return null

  return (
    <section className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-border px-4 py-4">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-primary">Comparativa global</p>
          <h2 className="mt-1 flex items-center gap-2 text-lg font-semibold"><Trophy size={18} /> Mapa comparativo de modelos</h2>
          <p className="mt-1 max-w-2xl text-xs text-muted-foreground">Un modelo por backend, con su último resultado válido en cada prueba, sea cual sea la máquina donde se midió. Pasa el ratón por una celda para ver de dónde sale.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <label className="space-y-1 text-xs text-muted-foreground"><span className="block">Buscar</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="modelo…" className="w-36 rounded-md border border-border bg-background px-2.5 py-2 text-sm text-foreground" /></label>
          <label className="space-y-1 text-xs text-muted-foreground"><span className="block">Backend</span><select value={backend} onChange={(event) => setBackend(event.target.value)} className="rounded-md border border-border bg-background px-2.5 py-2 text-sm text-foreground"><option value="">Todos</option>{backends.map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
          <label className="space-y-1 text-xs text-muted-foreground"><span className="block">Versión oCabra</span><select value={ocabraVersion} onChange={(event) => setOcabraVersion(event.target.value)} className="rounded-md border border-border bg-background px-2.5 py-2 text-sm text-foreground"><option value="">Todas</option>{options.versions.map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
          <label className="space-y-1 text-xs text-muted-foreground"><span className="block">Hardware</span><select value={hardware} onChange={(event) => setHardware(event.target.value)} className="max-w-56 rounded-md border border-border bg-background px-2.5 py-2 text-sm text-foreground"><option value="">Todo</option>{options.hardware.map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
        </div>
      </div>

      <div className="space-y-4 p-4">
        {((!hardware && options.hardware.length > 1) || (!ocabraVersion && options.versions.length > 1)) && (
          <div className="flex gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-100">
            <Info size={15} className="mt-0.5 shrink-0" />
            <p><span className="font-medium">Cohorte mixta.</span> {!hardware && "Se combinan resultados medidos en hardware distinto. "}{!ocabraVersion && "También pueden proceder de versiones diferentes de oCabra. "}Filtra arriba cuando necesites una comparación estrictamente homogénea; abre una fila para auditar la procedencia.</p>
          </div>
        )}
        <div className="grid gap-2 sm:grid-cols-3 xl:grid-cols-7">
          <div className="rounded-lg border border-primary/40 bg-primary/5 p-3 xl:col-span-2">
            <p className="flex items-center gap-1.5 text-xs text-muted-foreground"><Trophy size={13} /> Mejor puntuación · {activeProfile?.label ?? "personalizado"}</p>
            {eligible[0] ? <><p className="mt-1.5 truncate font-mono text-sm font-semibold" title={eligible[0].model}>{eligible[0].model}</p><div className="flex items-center justify-between"><BackendBadge backend={eligible[0].backend} /><span className="text-lg font-semibold">{eligible[0].score.toFixed(1)}</span></div></> : <p className="mt-2 text-xs text-muted-foreground">Faltan resultados</p>}
          </div>
          {leaders.map(({ dimension, row }) => (
            <div key={dimension} className="rounded-lg border border-border bg-background p-3" title={DIMENSION_HELP[dimension]}>
              <p className="text-xs text-muted-foreground">{DIMENSION_LABELS[dimension]}</p>
              {row ? <><p className="mt-1.5 truncate font-mono text-xs font-medium" title={`${row.model} · ${row.backend}`}>{row.model}</p><p className="text-sm font-semibold">{row.cells[dimension]!.label}</p></> : <p className="mt-2 text-xs text-muted-foreground">—</p>}
            </div>
          ))}
        </div>

        <div>
          <p className="mb-2 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-muted-foreground"><SlidersHorizontal size={13} /> Objetivo de la puntuación</p>
          <div className="flex flex-wrap items-center gap-2">
            {RANKING_PROFILES.map((profile) => <button key={profile.id} type="button" onClick={() => setProfileId(profile.id)} title={profile.description} className={`rounded-full border px-3 py-1.5 text-xs ${profileId === profile.id ? "border-primary bg-primary/10 text-primary" : "border-border text-muted-foreground hover:text-foreground"}`}>{profile.label}</button>)}
            <button type="button" onClick={() => setProfileId("custom")} className={`rounded-full border px-3 py-1.5 text-xs ${profileId === "custom" ? "border-primary bg-primary/10 text-primary" : "border-border text-muted-foreground hover:text-foreground"}`}>Personalizado</button>
            <span className="text-xs text-muted-foreground">{activeProfile?.description ?? "Ajusta cada peso; se normalizan al 100 %."}</span>
          </div>
          {profileId === "custom" && <div className="mt-3 grid gap-3 rounded-lg border border-border bg-background p-3 sm:grid-cols-3 xl:grid-cols-6">{(Object.keys(FACTOR_LABELS) as RankingFactor[]).map((factor) => <label key={factor} className="text-xs"><span className="flex justify-between"><span>{FACTOR_LABELS[factor]}</span><span className="font-mono text-muted-foreground">{(normalized[factor] * 100).toFixed(0)} %</span></span><input type="range" min="0" max="50" step="1" value={customWeights[factor]} onChange={(event) => setCustomWeights((current) => ({ ...current, [factor]: Number(event.target.value) }))} className="mt-1 w-full accent-primary" /></label>)}</div>}
        </div>

        {rows.length === 0
          ? <div className="rounded-lg border border-dashed border-border py-10 text-center"><Info size={22} className="mx-auto text-muted-foreground" /><p className="mt-2 text-sm">No hay resultados con estos filtros.</p></div>
          : <>
            <Section icon={<Table2 size={15} />} title="Modelo × prueba" subtitle="Cada celda es el último resultado válido; cuanto más intenso, mejor dentro de su columna. Pulsa una fila para ver el detalle o una cabecera para ordenar.">
              <MatrixTable rows={rows} weights={weights} selectedId={selectedId} onSelect={toggleSelection} />
              {rows.some((row) => Object.keys(row.outdated ?? {}).length > 0) && (
                <p className="mt-2 text-[11px] text-muted-foreground"><span className="text-amber-300/80">v. anterior</span>: la única nota de esa prueba es de una versión anterior del benchmark (casos o puntuación distintos) y no cuenta; hay que volver a medirlo.</p>
              )}
              {rows.some((row) => QUALITY_DIMENSIONS.some((dimension) => row.cells[dimension]?.newerWithoutScore)) && (
                <p className="mt-2 text-[11px] text-muted-foreground"><span className="text-amber-300">●</span> Hay una ejecución más reciente de esa prueba que no dio nota (Escriba sin cobertura ni precisión, por ejemplo): se muestra la última que sí la dio.</p>
              )}
            </Section>
            <div className="grid gap-4 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
              <Section icon={<Cpu size={15} />} title="Calidad frente a velocidad" subtitle={`Modelos clasificados con medida de velocidad.${fastest ? ` El más rápido: ${fastest.model} (${Math.round(fastest.speedTokS ?? 0)} tok/s).` : ""} La velocidad depende de la GPU donde se midió.`}>
                <QualitySpeedChart rows={rows} pareto={pareto} selectedId={selectedId} onSelect={toggleSelection} />
              </Section>
              <Section icon={<GitCompare size={15} />} title="El mismo modelo con otro backend" subtitle="Mismos pesos servidos con distinto motor.">
                <BackendComparison rows={rows} />
              </Section>
            </div>
          </>}
      </div>
    </section>
  )
}
