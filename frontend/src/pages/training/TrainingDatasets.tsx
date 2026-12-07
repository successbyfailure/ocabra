import { useEffect, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { Database, Hammer, Loader2, Plus, Trash2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { EmptyState } from "@/components/common/EmptyState"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { TrainingDataset, TrainingRecipe } from "@/types"
import { ConfirmAction } from "./common/ConfirmAction"
import { Field, inputCls, labelCls } from "./common/fields"
import { fmtNumber } from "./common/format"
import { LogViewer } from "./common/LogViewer"
import { MetricCards } from "./common/MetricCards"
import { StatusBadge } from "./common/StatusBadge"
import { RecipeEditor } from "./RecipeForm"
import { categoryLabel, isNumberMap, isObject, quotaTotal, type JsonObject } from "./recipeLogic"

/** Tabla «por fuente» de stats.json si viene como {fuente: {campo: número}}. */
export function statsTable(stats: Record<string, unknown> | null): { columns: string[]; rows: [string, Record<string, unknown>][] } | null {
  const bySource = (stats?.by_source ?? stats?.sources ?? null) as Record<string, unknown> | null
  if (!bySource || typeof bySource !== "object" || Array.isArray(bySource)) return null
  const rows = Object.entries(bySource).filter(([, v]) => v && typeof v === "object" && !Array.isArray(v)) as [string, Record<string, unknown>][]
  const columns = [...new Set(rows.flatMap(([, v]) => Object.keys(v).filter((k) => typeof v[k] === "number")))]
  return rows.length && columns.length ? { columns, rows } : null
}

export interface StatsSections {
  scalars: [string, string][]
  maps: [string, [string, number][]][]
  matrices: [string, { columns: string[]; rows: [string, Record<string, unknown>][] }][]
  rest: Record<string, unknown>
}

/** Reparte stats.json en datos sueltos, tablas «clave → número» y tablas por fuente; lo demás queda aparte. */
export function statsSections(stats: Record<string, unknown> | null): StatsSections {
  const out: StatsSections = { scalars: [], maps: [], matrices: [], rest: {} }
  for (const [key, value] of Object.entries(stats ?? {})) {
    if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") {
      out.scalars.push([key, typeof value === "number" ? fmtNumber(value, 4) : String(value)])
    } else if (isNumberMap(value)) {
      out.maps.push([key, Object.entries(value)])
    } else if (isObject(value)) {
      const rows = Object.entries(value).filter(([, v]) => isObject(v)) as [string, Record<string, unknown>][]
      const columns = [...new Set(rows.flatMap(([, v]) => Object.keys(v).filter((k) => typeof v[k] === "number")))]
      if (rows.length && columns.length) out.matrices.push([key, { columns, rows }])
      else out.rest[key] = value
    } else if (value != null) out.rest[key] = value
  }
  return out
}

function StatsView({ stats }: { stats: Record<string, unknown> | null }) {
  const sec = statsSections(stats)
  return (
    <div className="space-y-3 text-xs">
      <MetricCards columns={4} items={sec.scalars.map(([label, value]) => ({ label: label.replace(/_/g, " "), value }))} />
      {sec.maps.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2">
          {sec.maps.map(([title, entries]) => (
            <table key={title} className="w-full">
              <caption className="pb-1 text-left text-muted-foreground">{title.replace(/_/g, " ")}</caption>
              <tbody>
                {entries.map(([k, v]) => (
                  <tr key={k} className="border-t border-border/50">
                    <td className="px-2 py-0.5">{categoryLabel(k)}</td>
                    <td className="px-2 py-0.5 text-right font-mono">{fmtNumber(v, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ))}
        </div>
      )}
      {sec.matrices.map(([title, table]) => (
        <div key={title} className="overflow-x-auto">
          <table className="w-full">
            <caption className="pb-1 text-left text-muted-foreground">{title.replace(/_/g, " ")}</caption>
            <thead>
              <tr className="text-left text-muted-foreground">
                <th className="px-2 py-1" />
                {table.columns.map((c) => <th key={c} className="px-2 py-1 text-right">{c}</th>)}
              </tr>
            </thead>
            <tbody>
              {table.rows.map(([source, values]) => (
                <tr key={source} className="border-t border-border/50">
                  <td className="px-2 py-1 font-mono">{source}</td>
                  {table.columns.map((c) => (
                    <td key={c} className="px-2 py-1 text-right font-mono">{typeof values[c] === "number" ? (values[c] as number).toLocaleString() : ""}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
      {Object.keys(sec.rest).length > 0 && (
        <details>
          <summary className="cursor-pointer text-muted-foreground">Más datos</summary>
          <pre className="mt-1 max-h-60 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(sec.rest, null, 2)}</pre>
        </details>
      )}
    </div>
  )
}

type Msg = { role?: string; content?: unknown; reasoning_content?: unknown; tool_calls?: unknown }

function contentText(c: unknown): string {
  if (typeof c === "string") return c
  if (Array.isArray(c)) return c.map((p) => (isObject(p) && typeof p.text === "string" ? p.text : "")).join("")
  return c == null ? "" : JSON.stringify(c)
}

const ROLE_LABELS: Record<string, string> = { system: "Sistema", user: "Usuario", assistant: "Asistente", tool: "Herramienta" }

/** Un ejemplo del dataset como conversación (o JSON si no tiene «messages»). */
export function ExampleView({ example }: { example: Record<string, unknown> }) {
  const messages = Array.isArray(example.messages) ? (example.messages as Msg[]) : null
  if (!messages) return <pre className="max-h-60 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(example, null, 2)}</pre>
  const tools = Array.isArray(example.tools) ? example.tools.length : 0
  return (
    <div className="space-y-1 rounded-md border border-border p-2 text-[11px]">
      <p className="text-muted-foreground">
        {[example.category && `categoría ${String(example.category)}`, tools && `${tools} herramienta${tools === 1 ? "" : "s"}`, example.source && `fuente ${String(example.source)}`]
          .filter(Boolean)
          .join(" · ")}
      </p>
      {messages.map((m, i) => (
        <div key={i} className={`rounded px-2 py-1 ${m.role === "assistant" ? "bg-primary/10" : m.role === "tool" ? "bg-muted/50" : "bg-muted/20"}`}>
          <span className="font-medium">{ROLE_LABELS[m.role ?? ""] ?? m.role}</span>
          {m.reasoning_content ? <p className="whitespace-pre-wrap italic text-muted-foreground">{contentText(m.reasoning_content)}</p> : null}
          {contentText(m.content) && <p className="whitespace-pre-wrap">{contentText(m.content)}</p>}
          {Array.isArray(m.tool_calls) && m.tool_calls.length > 0 && (
            <pre className="whitespace-pre-wrap font-mono">
              {m.tool_calls
                .map((tc) => {
                  const fn = isObject(tc) && isObject(tc.function) ? tc.function : (tc as Record<string, unknown>)
                  const args = fn?.arguments
                  return `→ ${String(fn?.name ?? "?")}(${typeof args === "string" ? args : JSON.stringify(args)})`
                })
                .join("\n")}
            </pre>
          )}
        </div>
      ))}
    </div>
  )
}

/** Resumen de la receta: total, cupos y fuentes. */
function RecipeSummary({ recipe }: { recipe: Record<string, unknown> }) {
  const cats = isNumberMap(recipe.categories) ? recipe.categories : null
  const sources = Array.isArray(recipe.sources) ? recipe.sources.filter(isObject) : []
  return (
    <div className="space-y-1 text-xs">
      {cats && (
        <p>
          <span className="text-muted-foreground">Cupos ({quotaTotal(cats).toLocaleString()}):</span>{" "}
          {Object.entries(cats).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(" · ")}
        </p>
      )}
      {sources.length > 0 && (
        <p>
          <span className="text-muted-foreground">Fuentes:</span> {sources.map((s) => `${String(s.id ?? s.repo ?? "?")}${s.license ? ` (${String(s.license)})` : ""}`).join(" · ")}
        </p>
      )}
      <details>
        <summary className="cursor-pointer text-muted-foreground">JSON</summary>
        <pre className="mt-1 max-h-80 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(recipe, null, 2)}</pre>
      </details>
    </div>
  )
}

function DatasetCard({ dataset, onChanged }: { dataset: TrainingDataset; onChanged: () => void }) {
  const [sample, setSample] = useState<Record<string, unknown>[] | null>(null)
  const building = dataset.status === "building"

  const build = async () => {
    try {
      await api.training.datasets.build(dataset.id)
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo construir")
    }
  }
  const rebuild = dataset.status === "ready"
  const buildButton = (
    <>
      <Hammer size={12} /> {rebuild ? "Reconstruir" : "Construir"}
    </>
  )

  return (
    <div className="space-y-3 rounded-lg border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="font-semibold">{dataset.name}</h3>
            <StatusBadge status={dataset.status} />
          </div>
          {dataset.description && <p className="text-xs text-muted-foreground">{dataset.description}</p>}
          {dataset.trainExamples != null && (
            <p className="text-xs text-muted-foreground">
              {dataset.trainExamples.toLocaleString()} de entrenamiento · {(dataset.evalExamples ?? 0).toLocaleString()} de evaluación
            </p>
          )}
          {building && dataset.progress && (
            <p className="text-xs text-blue-300">{Object.entries(dataset.progress).map(([k, v]) => `${k.replace(/_/g, " ")}: ${String(v)}`).join(" · ")}</p>
          )}
        </div>
        <div className="flex gap-2">
          {!building &&
            (rebuild ? (
              <ConfirmAction
                title="Reconstruir el dataset"
                description="Se vuelven a descargar y mezclar las fuentes y se sustituyen los ficheros actuales. Los entrenamientos ya lanzados conservan su copia."
                confirmLabel="Reconstruir"
                variant="default"
                onConfirm={build}
              >
                {buildButton}
              </ConfirmAction>
            ) : (
              <button type="button" onClick={() => void build()} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
                {buildButton}
              </button>
            ))}
          {!building && (
            <ConfirmAction
              title="Borrar el dataset"
              description="Se borran sus ficheros. Los entrenamientos que lo usaron conservan su copia."
              confirmLabel="Borrar"
              onConfirm={async () => {
                try {
                  await api.training.datasets.remove(dataset.id)
                  onChanged()
                } catch (e) {
                  toast.error(e instanceof Error ? e.message : "Error")
                }
              }}
            >
              <Trash2 size={12} /> Borrar
            </ConfirmAction>
          )}
        </div>
      </div>
      {dataset.error && <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{dataset.error}</pre>}
      {dataset.stats && <StatsView stats={dataset.stats} />}
      <div className="space-y-2 text-xs">
        <LogViewer load={() => api.training.datasets.log(dataset.id, 200).then((r) => r.lines)} active={building} sourceKey={dataset.id} />
        {dataset.status === "ready" && (
          <details onToggle={(e) => (e.target as HTMLDetailsElement).open && sample === null && api.training.datasets.sample(dataset.id, 3).then((r) => setSample(r.examples)).catch(() => setSample([]))}>
            <summary className="cursor-pointer text-muted-foreground">Ejemplos</summary>
            <div className="mt-1 max-h-[32rem] space-y-2 overflow-auto">
              {sample === null ? <p className="text-muted-foreground">Cargando…</p> : sample.map((ex, i) => <ExampleView key={i} example={ex} />)}
              {sample !== null && (
                <button type="button" onClick={() => api.training.datasets.sample(dataset.id, 3).then((r) => setSample(r.examples)).catch(() => undefined)} className="rounded-md border border-border px-2 py-1 hover:bg-muted">
                  Otros 3
                </button>
              )}
            </div>
          </details>
        )}
        <details>
          <summary className="cursor-pointer text-muted-foreground">Receta</summary>
          <div className="mt-1"><RecipeSummary recipe={dataset.recipe} /></div>
        </details>
      </div>
    </div>
  )
}

function NewDatasetDialog({ open, onOpenChange, onCreated }: { open: boolean; onOpenChange: (o: boolean) => void; onCreated: () => void }) {
  const [recipes, setRecipes] = useState<TrainingRecipe[]>([])
  const [key, setKey] = useState("")
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [recipe, setRecipe] = useState<JsonObject>({})
  const [busy, setBusy] = useState(false)

  const original = (recipes.find((r) => r.key === key)?.recipe ?? null) as JsonObject | null

  useEffect(() => {
    if (!open) return
    api.training
      .recipes()
      .then((list) => {
        setRecipes(list)
        if (list[0]) {
          setKey(list[0].key)
          setName(list[0].key)
          setRecipe(list[0].recipe as JsonObject)
        }
      })
      .catch(() => setRecipes([]))
  }, [open])

  const pick = (value: string) => {
    setKey(value)
    const found = recipes.find((r) => r.key === value)
    if (found) {
      setName(found.key)
      setRecipe(found.recipe as JsonObject)
    }
  }

  const submit = async () => {
    setBusy(true)
    try {
      const created = await api.training.datasets.create({ name: name.trim(), description: description || null, recipe })
      await api.training.datasets.build(created.id)
      toast.success("Dataset creado; construyéndolo")
      onCreated()
      onOpenChange(false)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear")
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-3xl -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
          <Dialog.Title className="text-lg font-semibold">Nuevo dataset</Dialog.Title>
          <Dialog.Description className="mt-1 text-sm text-muted-foreground">
            Se descargan las fuentes de la receta, se normalizan al formato OpenAI, se deduplican y se quita lo que
            coincida con BFCL. Las fuentes y sus licencias están en docs/training/DATASETS.md.
          </Dialog.Description>
          <div className="mt-4 space-y-3">
            <div>
              <span className={labelCls}>Partir de la receta</span>
              <StyledSelect value={key} onValueChange={pick} className="w-full" placeholder="Sin recetas de serie" options={recipes.map((r) => ({ value: r.key, label: r.key }))} />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Nombre del dataset">{(id) => <input id={id} className={inputCls} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
              <Field label="Descripción (opcional)">{(id) => <input id={id} className={inputCls} value={description} onChange={(e) => setDescription(e.target.value)} />}</Field>
            </div>
            <RecipeEditor key={key} recipe={recipe} onChange={setRecipe} original={original} />
          </div>
          <div className="mt-4 flex justify-end gap-2">
            <Dialog.Close className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted">Cancelar</Dialog.Close>
            <button type="button" disabled={busy || !name.trim()} onClick={() => void submit()} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              {busy && <Loader2 size={14} className="animate-spin" />} Crear y construir
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

export function TrainingDatasets({ datasets, onChanged }: { datasets: TrainingDataset[]; onChanged: () => void }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="space-y-3">
      <div className="flex justify-end">
        <button type="button" onClick={() => setOpen(true)} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground">
          <Plus size={14} /> Nuevo dataset
        </button>
      </div>
      {datasets.length === 0 ? (
        <EmptyState icon={<Database size={18} />} title="Sin datasets" description="Crea uno a partir de la receta de tool calling para empezar." />
      ) : (
        datasets.map((d) => <DatasetCard key={d.id} dataset={d} onChanged={onChanged} />)
      )}
      <NewDatasetDialog open={open} onOpenChange={setOpen} onCreated={onChanged} />
    </div>
  )
}
