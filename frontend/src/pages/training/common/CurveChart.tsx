import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

export interface CurveSeries {
  /** Clave única de la serie en la gráfica. */
  key: string
  name: string
  color: string
  axis?: "left" | "right"
  dashed?: boolean
  points: [number, number][]
}

/** Paleta para superponer trabajos (uno por color) en «Comparar». */
export const JOB_COLORS = ["#60a5fa", "#f59e0b", "#a78bfa"]

/** Series conocidas de las curvas (loss, acierto, FA/h…). */
export const KNOWN_SERIES: Record<string, { name: string; color: string; axis: "left" | "right" }> = {
  loss: { name: "loss", color: "#60a5fa", axis: "left" },
  eval_loss: { name: "loss (eval)", color: "#f59e0b", axis: "left" },
  recall: { name: "acierto", color: "#34d399", axis: "right" },
  ambient_faph: { name: "falsas activaciones/h", color: "#f87171", axis: "right" },
}

const EXTRA = ["#a78bfa", "#2dd4bf", "#fb923c"]

/** Series de una curva tal cual la guarda el backend: ``{serie: [[paso, valor], …]}``. */
export function seriesFromCurve(curve: Record<string, unknown> | null | undefined): CurveSeries[] {
  const out: CurveSeries[] = []
  let extra = 0
  for (const [key, raw] of Object.entries(curve ?? {})) {
    if (!Array.isArray(raw)) continue
    const points = raw.filter((p): p is [number, number] => Array.isArray(p) && p.length >= 2 && typeof p[0] === "number" && typeof p[1] === "number")
    if (!points.length) continue
    const known = KNOWN_SERIES[key]
    out.push({
      key,
      name: known?.name ?? key,
      color: known?.color ?? EXTRA[extra++ % EXTRA.length],
      axis: known?.axis ?? "right",
      points,
    })
  }
  return out
}

/** Filas por paso con una columna por serie (lo que pide recharts). */
export function mergeSeries(series: CurveSeries[]): Record<string, number>[] {
  const rows = new Map<number, Record<string, number>>()
  for (const s of series) {
    for (const [x, y] of s.points) rows.set(x, { ...rows.get(x), step: x, [s.key]: y })
  }
  return [...rows.values()].sort((a, b) => a.step - b.step)
}

export function CurveChart({ series, height = 220, xLabel }: { series: CurveSeries[]; height?: number; xLabel?: string }) {
  const rows = mergeSeries(series)
  if (rows.length < 2) return null
  const hasRight = series.some((s) => s.axis === "right")
  const hasLeft = series.some((s) => (s.axis ?? "left") === "left")
  return (
    <div style={{ height }} data-testid="curve-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 5, right: 10, bottom: xLabel ? 15 : 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
          <XAxis dataKey="step" type="number" domain={["dataMin", "dataMax"]} fontSize={11}
            label={xLabel ? { value: xLabel, position: "insideBottom", offset: -8, fontSize: 11 } : undefined} />
          {hasLeft && <YAxis yAxisId="left" fontSize={11} domain={["auto", "auto"]} />}
          {hasRight && <YAxis yAxisId="right" orientation="right" fontSize={11} domain={["auto", "auto"]} />}
          <Tooltip />
          <Legend />
          {series.map((s) => (
            <Line
              key={s.key}
              yAxisId={s.axis ?? "left"}
              type="monotone"
              dataKey={s.key}
              name={s.name}
              stroke={s.color}
              strokeDasharray={s.dashed ? "4 3" : undefined}
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

/**
 * Curvas de varios trabajos superpuestas: un color por trabajo, línea
 * discontinua para la segunda serie (eval, FA/h…).
 */
export function overlaySeries(
  jobs: { name: string; curve: Record<string, unknown> | null | undefined }[],
  keys: string[],
): CurveSeries[] {
  const out: CurveSeries[] = []
  jobs.forEach((job, i) => {
    const own = seriesFromCurve(job.curve)
    keys.forEach((key, k) => {
      const s = own.find((x) => x.key === key)
      if (!s) return
      out.push({ ...s, key: `${i}:${key}`, name: `${job.name} · ${s.name}`, color: JOB_COLORS[i % JOB_COLORS.length], dashed: k > 0 })
    })
  })
  return out
}
