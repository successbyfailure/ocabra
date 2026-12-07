// Formato compartido por los entrenamientos LoRA y las palabras de activación.

export { formatBytes, formatSeconds } from "@/lib/format"

/** Fracción 0–1 → «12,5 %». */
export function pct(v: number | null | undefined, digits = 0): string {
  return v == null || !Number.isFinite(v) ? "—" : `${(v * 100).toLocaleString(undefined, { maximumFractionDigits: digits })} %`
}

/** Tiempo entre dos fechas ISO (o hasta ``now``): «12 min», «2 h 5 min». */
export function elapsed(start: string | null, end: string | null, now = Date.now()): string {
  if (!start) return ""
  const ms = (end ? Date.parse(end) : now) - Date.parse(start)
  if (!Number.isFinite(ms) || ms < 0) return ""
  return formatMinutes(Math.floor(ms / 60000))
}

export function formatMinutes(minutes: number): string {
  if (minutes < 60) return `${minutes} min`
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return m ? `${h} h ${m} min` : `${h} h`
}

export function num(value: string, fallback: number): number {
  if (value.trim() === "") return fallback
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

export function fmtNumber(v: unknown, digits = 0): string {
  return typeof v === "number" && Number.isFinite(v) ? v.toLocaleString(undefined, { maximumFractionDigits: digits }) : "—"
}
