import { useEffect, useMemo, useRef, useState } from "react"
import { Check, ChevronDown, Search, Sparkles } from "lucide-react"
import { cn } from "@/lib/cn"
import type { ModelState } from "@/types"
import type { Agent } from "@/types/agents"

interface ModelSelectorProps {
  models: ModelState[]
  selectedModelId: string
  onSelect: (modelId: string) => void
  agents?: Agent[]
}

type Item = { id: string; title: string; hint: string; loaded: boolean; agent: boolean }

const STATUS_LABEL: Record<string, string> = {
  loaded: "cargado",
  loading: "cargando…",
  configured: "en frío",
  unloaded: "en frío",
  error: "error",
}

/** Lo que distingue dos modelos con el mismo nombre: backend y id. */
function hintOf(m: ModelState): string {
  return `${m.backendType} · ${m.modelId.split("/").slice(1).join("/") || m.modelId}`
}

/** Selector de modelo con búsqueda: cargados primero, luego en frío y, en
 *  la pestaña Texto, los agentes. Sustituye al ``<select>`` nativo, que con
 *  45 entradas mezcladas y nombres repetidos no se podía usar. */
export function ModelSelector({ models, selectedModelId, onSelect, agents = [] }: ModelSelectorProps) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState("")
  const [cursor, setCursor] = useState(0)
  const rootRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase()
    const hit = (...texts: string[]) => !q || texts.some((t) => t.toLowerCase().includes(q))
    const toItem = (m: ModelState): Item => ({
      id: m.modelId,
      title: m.displayName,
      hint: hintOf(m),
      loaded: m.status === "loaded",
      agent: false,
    })
    const byName = (a: ModelState, b: ModelState) => a.displayName.localeCompare(b.displayName)
    const matching = models.filter((m) => hit(m.displayName, m.modelId, m.backendType))
    const remote = (m: ModelState) => (m.backendType as string) === "remote"
    const out: { label: string; items: Item[] }[] = [
      { label: "Cargados", items: matching.filter((m) => m.status === "loaded").sort(byName).map(toItem) },
      { label: "Disponibles (se cargan al usarlos)", items: matching.filter((m) => m.status !== "loaded" && !remote(m)).sort(byName).map(toItem) },
      { label: "En otros nodos de la federación", items: matching.filter((m) => m.status !== "loaded" && remote(m)).sort(byName).map(toItem) },
      {
        label: "Agentes",
        items: agents
          .filter((a) => hit(a.displayName, a.slug))
          .map((a) => ({ id: `agent/${a.slug}`, title: a.displayName, hint: `agent/${a.slug}`, loaded: false, agent: true })),
      },
    ]
    return out.filter((g) => g.items.length)
  }, [models, agents, query])
  const flat = groups.flatMap((g) => g.items)

  const selectedModel = models.find((m) => m.modelId === selectedModelId) ?? null
  const selectedAgent = selectedModelId.startsWith("agent/") ? agents.find((a) => `agent/${a.slug}` === selectedModelId) ?? null : null

  useEffect(() => {
    if (!open) return
    setCursor(Math.max(0, flat.findIndex((i) => i.id === selectedModelId)))
    const t = window.setTimeout(() => inputRef.current?.focus(), 0)
    const onDown = (e: MouseEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setOpen(false)
    }
    window.addEventListener("mousedown", onDown)
    return () => {
      window.clearTimeout(t)
      window.removeEventListener("mousedown", onDown)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  const choose = (id: string) => {
    onSelect(id)
    setOpen(false)
    setQuery("")
  }

  return (
    <div ref={rootRef} className="relative min-w-0 flex-1">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Seleccionar modelo"
        data-testid="model-picker"
        className="flex w-full min-w-0 items-center gap-2 rounded-md border border-border bg-background px-3 py-1.5 text-left text-sm hover:bg-muted/40"
      >
        {selectedAgent ? <Sparkles size={14} className="shrink-0 text-primary" /> : null}
        <span className="truncate font-medium">{selectedAgent?.displayName ?? selectedModel?.displayName ?? "Elige un modelo"}</span>
        {selectedModel && <span className="hidden truncate text-xs text-muted-foreground md:inline">{hintOf(selectedModel)}</span>}
        <ChevronDown size={14} className="ml-auto shrink-0 text-muted-foreground" />
      </button>
      {open && (
        <div className="absolute left-0 right-0 top-full z-50 mt-1 overflow-hidden rounded-md border border-border bg-popover shadow-lg" role="listbox">
          <div className="flex items-center gap-2 border-b border-border px-3 py-2">
            <Search size={14} className="text-muted-foreground" />
            <input
              ref={inputRef}
              value={query}
              onChange={(e) => {
                setQuery(e.target.value)
                setCursor(0)
              }}
              onKeyDown={(e) => {
                if (e.key === "ArrowDown") {
                  e.preventDefault()
                  setCursor((c) => Math.min(flat.length - 1, c + 1))
                } else if (e.key === "ArrowUp") {
                  e.preventDefault()
                  setCursor((c) => Math.max(0, c - 1))
                } else if (e.key === "Enter" && flat[cursor]) {
                  e.preventDefault()
                  choose(flat[cursor].id)
                } else if (e.key === "Escape") {
                  setOpen(false)
                }
              }}
              placeholder="Buscar por nombre, id o backend…"
              aria-label="Buscar modelo"
              className="w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground"
            />
          </div>
          <div className="max-h-[60vh] overflow-y-auto py-1">
            {flat.length === 0 && <p className="px-3 py-2 text-sm text-muted-foreground">Ningún modelo coincide.</p>}
            {groups.map((g) => (
              <div key={g.label}>
                <p className="px-3 pb-0.5 pt-2 text-[10.5px] font-semibold uppercase tracking-wide text-muted-foreground">{g.label}</p>
                {g.items.map((item) => {
                  const index = flat.indexOf(item)
                  const model = models.find((m) => m.modelId === item.id)
                  return (
                    <button
                      key={item.id}
                      type="button"
                      role="option"
                      aria-selected={item.id === selectedModelId}
                      onMouseEnter={() => setCursor(index)}
                      onClick={() => choose(item.id)}
                      className={cn(
                        "flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm",
                        index === cursor ? "bg-muted" : "",
                      )}
                    >
                      <span className={cn("h-2 w-2 shrink-0 rounded-full", item.agent ? "bg-primary" : item.loaded ? "bg-emerald-400" : "bg-muted-foreground/40")} />
                      <span className="truncate">{item.title}</span>
                      <span className="truncate text-xs text-muted-foreground">{item.hint}</span>
                      {model && !item.loaded && model.status !== "configured" && model.status !== "unloaded" && (
                        <span className="text-[10.5px] text-amber-300">{STATUS_LABEL[model.status] ?? model.status}</span>
                      )}
                      {item.id === selectedModelId && <Check size={14} className="ml-auto shrink-0 text-primary" />}
                    </button>
                  )
                })}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

/** Estado del modelo elegido, en una pastilla junto al selector. */
export function ModelStatusChip({ model, agentModel }: { model: ModelState | null; agentModel?: boolean }) {
  if (!model) return null
  const loaded = model.status === "loaded"
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-1 text-xs",
        loaded ? "bg-emerald-500/15 text-emerald-200" : model.status === "error" ? "bg-red-500/15 text-red-200" : "bg-amber-500/15 text-amber-200",
      )}
      title={loaded ? undefined : "La primera petición lo carga (en frío puede tardar 1-2 min)"}
      data-testid="model-status"
    >
      <span className={cn("h-1.5 w-1.5 rounded-full", loaded ? "bg-emerald-400" : model.status === "error" ? "bg-red-400" : "bg-amber-400")} />
      {agentModel ? "modelo del agente " : ""}
      {loaded ? "cargado" : model.status === "loading" ? "cargando…" : model.status === "error" ? "error" : "se carga al usarlo"}
    </span>
  )
}
