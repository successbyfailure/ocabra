export interface Stage {
  id: string
  label: string
}

/**
 * Escalera de etapas: hechas en verde, la actual en azul (con su %), las
 * siguientes en gris. ``current`` = índice de la etapa en curso (-1 si no se sabe).
 */
export function StageLadder({
  stages,
  current,
  completed,
  active,
  currentPct,
  failed,
}: {
  stages: Stage[]
  current: number
  completed: boolean
  active: boolean
  currentPct?: number | null
  failed?: boolean
}) {
  const cols = stages.length > 6 ? "grid-cols-4 lg:grid-cols-8" : stages.length > 4 ? "grid-cols-3 lg:grid-cols-6" : "grid-cols-4"
  return (
    <ol className={`grid gap-1 text-[11px] ${cols}`} aria-label="Etapas">
      {stages.map((s, i) => {
        const done = completed || (current >= 0 && i < current)
        const now = !completed && i === current
        const cls = done
          ? "bg-emerald-500/15 text-emerald-300"
          : now
            ? failed
              ? "bg-red-500/15 text-red-300"
              : active
                ? "bg-blue-500/20 text-blue-200"
                : "bg-amber-500/15 text-amber-300"
            : "bg-muted text-muted-foreground"
        return (
          <li key={s.id} aria-current={now ? "step" : undefined} className={`rounded px-1.5 py-1 text-center ${cls}`}>
            {s.label}
            {now && active && currentPct != null ? ` ${currentPct} %` : ""}
          </li>
        )
      })}
    </ol>
  )
}
