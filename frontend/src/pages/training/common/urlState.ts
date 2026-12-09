// Estado de la página Entrenamiento en la URL (?tab=…&job=…&compare=a,b&wizard=…),
// para poder enlazar un trabajo, recargar sin perder la selección y usar «atrás».

import { useCallback, useMemo } from "react"
import { useSearchParams } from "react-router"

export type TrainingTab = "jobs" | "datasets" | "wakeword"

export const TABS: TrainingTab[] = ["jobs", "datasets", "wakeword"]

/** Apartado dentro de «Palabras de activación». */
export type WakewordSection = "words" | "devices" | "recordings"

export const WAKEWORD_SECTIONS: WakewordSection[] = ["words", "devices", "recordings"]

export interface TrainingUrlState {
  tab: TrainingTab
  section: WakewordSection
  job: string | null
  compare: string[]
  /** Asistente de palabras de activación abierto: «new» o el id del trabajo que se mejora. */
  wizard: string | null
}

export const MAX_COMPARE = 3

export function readTrainingUrl(params: URLSearchParams): TrainingUrlState {
  const tab = params.get("tab")
  const compare = (params.get("compare") ?? "").split(",").map((s) => s.trim()).filter(Boolean)
  const section = params.get("section")
  return {
    tab: TABS.includes(tab as TrainingTab) ? (tab as TrainingTab) : "jobs",
    section: WAKEWORD_SECTIONS.includes(section as WakewordSection) ? (section as WakewordSection) : "words",
    job: params.get("job") || null,
    compare: [...new Set(compare)].slice(0, MAX_COMPARE),
    wizard: params.get("wizard") || null,
  }
}

/** Nuevos parámetros con ``patch`` aplicado; cambiar de pestaña limpia la selección. */
export function writeTrainingUrl(params: URLSearchParams, patch: Partial<TrainingUrlState>): URLSearchParams {
  const current = readTrainingUrl(params)
  const next: TrainingUrlState = { ...current, ...patch }
  if (patch.tab && patch.tab !== current.tab) {
    if (!("job" in patch)) next.job = null
    if (!("compare" in patch)) next.compare = []
    if (!("wizard" in patch)) next.wizard = null
    if (!("section" in patch)) next.section = "words"
  }
  const out = new URLSearchParams(params)
  const set = (key: string, value: string | null) => (value ? out.set(key, value) : out.delete(key))
  set("tab", next.tab === "jobs" ? null : next.tab)
  set("section", next.section === "words" ? null : next.section)
  set("job", next.job)
  set("compare", next.compare.length ? next.compare.slice(0, MAX_COMPARE).join(",") : null)
  set("wizard", next.wizard)
  return out
}

/** Alterna un id en la lista de comparación (máximo 3). */
export function toggleCompare(list: string[], id: string): string[] {
  if (list.includes(id)) return list.filter((x) => x !== id)
  return list.length >= MAX_COMPARE ? list : [...list, id]
}

export function useTrainingUrlState(): [TrainingUrlState, (patch: Partial<TrainingUrlState>, replace?: boolean) => void] {
  const [params, setParams] = useSearchParams()
  const state = useMemo(() => readTrainingUrl(params), [params])
  const update = useCallback(
    (patch: Partial<TrainingUrlState>, replace = false) => setParams((prev) => writeTrainingUrl(prev, patch), { replace }),
    [setParams],
  )
  return [state, update]
}
