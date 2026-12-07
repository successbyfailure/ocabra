import type { ReactNode } from "react"
import { Search } from "lucide-react"
import { StyledSelect } from "@/components/common/StyledSelect"
import { StatusBadge, isActive } from "./StatusBadge"

export interface JobRowData {
  id: string
  title: string
  status: string
  subtitle?: ReactNode
  meta?: string
  icon?: ReactNode
  /** % global (0–100) o null si no se sabe; solo se pinta si está en marcha. */
  progress?: number | null
  waiting?: boolean
}

export function JobRow({
  row,
  selected,
  onSelect,
  compareMode,
  compared,
  onToggleCompare,
  compareDisabled,
}: {
  row: JobRowData
  selected: boolean
  onSelect: () => void
  compareMode?: boolean
  compared?: boolean
  onToggleCompare?: () => void
  compareDisabled?: boolean
}) {
  const active = isActive(row.status)
  return (
    <div className={`flex items-stretch gap-2 rounded-lg border ${selected ? "border-primary bg-primary/5" : "border-border bg-card"}`}>
      {compareMode && (
        <label className="flex items-center pl-3">
          <input
            type="checkbox"
            checked={!!compared}
            disabled={compareDisabled && !compared}
            onChange={onToggleCompare}
            aria-label={`Comparar ${row.title}`}
          />
        </label>
      )}
      <button type="button" onClick={onSelect} aria-current={selected ? "true" : undefined} className="min-w-0 flex-1 p-3 text-left hover:bg-muted/30">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate font-medium">{row.title}</span>
          <StatusBadge status={row.status} waiting={row.waiting} />
        </div>
        <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
          {row.icon}
          <span className="truncate">{row.subtitle}</span>
          {row.meta && <span className="ml-auto shrink-0">{row.meta}</span>}
        </div>
        {active && (
          <div className="mt-2 h-1 overflow-hidden rounded-full bg-muted">
            <div className={`h-full ${row.waiting ? "bg-amber-400" : "bg-primary"}`} style={{ width: `${row.progress ?? 3}%` }} />
          </div>
        )}
      </button>
    </div>
  )
}

export interface JobFilterState {
  search: string
  status: string
  kind: string
}

export const EMPTY_FILTER: JobFilterState = { search: "", status: "all", kind: "all" }

/** Grupos de estado del filtro: en marcha / terminados / fallidos o cancelados. */
export const STATUS_FILTERS = [
  { value: "all", label: "Todos los estados" },
  { value: "active", label: "En marcha" },
  { value: "completed", label: "Terminados" },
  { value: "failed", label: "Fallidos o cancelados" },
]

export function matchesStatus(status: string, filter: string): boolean {
  if (filter === "all") return true
  if (filter === "active") return isActive(status)
  if (filter === "failed") return status === "failed" || status === "cancelled"
  return status === filter
}

/** Filtra por estado, tipo (modelo base / idioma) y texto (sin acentos ni mayúsculas). */
export function filterJobs<T>(
  jobs: T[],
  filter: JobFilterState,
  get: (job: T) => { status: string; kind: string; text: string },
): T[] {
  const needle = fold(filter.search.trim())
  return jobs.filter((job) => {
    const g = get(job)
    return (
      matchesStatus(g.status, filter.status) &&
      (filter.kind === "all" || g.kind === filter.kind) &&
      (!needle || fold(g.text).includes(needle))
    )
  })
}

function fold(text: string): string {
  return text.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase()
}

export function JobFilters({
  value,
  onChange,
  kinds,
  kindLabel,
  placeholder,
}: {
  value: JobFilterState
  onChange: (v: JobFilterState) => void
  kinds: { value: string; label: string }[]
  kindLabel: string
  placeholder: string
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <label className="relative min-w-40 flex-1">
        <span className="sr-only">Buscar</span>
        <Search size={13} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-muted-foreground" />
        <input
          type="search"
          value={value.search}
          onChange={(e) => onChange({ ...value, search: e.target.value })}
          placeholder={placeholder}
          className="w-full rounded-md border border-border bg-background py-1.5 pl-7 pr-2 text-sm"
        />
      </label>
      <StyledSelect value={value.status} onValueChange={(status) => onChange({ ...value, status })} options={STATUS_FILTERS} className="text-xs" />
      {kinds.length > 1 && (
        <StyledSelect
          value={value.kind}
          onValueChange={(kind) => onChange({ ...value, kind })}
          options={[{ value: "all", label: kindLabel }, ...kinds]}
          className="text-xs"
        />
      )}
    </div>
  )
}
