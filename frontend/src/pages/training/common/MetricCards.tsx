import { Hint } from "./fields"

export interface Metric {
  label: string
  value: string
  hint?: string
}

/** Rejilla de tarjetas «dato: valor» (informe, configuración usada…). */
export function MetricCards({ items, columns = 3 }: { items: Metric[]; columns?: 2 | 3 | 4 }) {
  if (!items.length) return null
  const cols = columns === 4 ? "sm:grid-cols-4" : columns === 2 ? "sm:grid-cols-2" : "sm:grid-cols-3"
  return (
    <dl className={`grid gap-2 text-xs ${cols}`}>
      {items.map((m) => (
        <div key={m.label} className="rounded-md bg-muted/30 px-2 py-1.5">
          <dt className="flex items-center gap-1 text-muted-foreground">
            {m.label}
            {m.hint && <Hint text={m.hint} />}
          </dt>
          <dd className="break-words font-mono">{m.value}</dd>
        </div>
      ))}
    </dl>
  )
}
