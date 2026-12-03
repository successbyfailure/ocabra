import { useEffect, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { Database, Hammer, Loader2, Plus, Trash2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"
import { EmptyState } from "@/components/common/EmptyState"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { TrainingDataset, TrainingRecipe } from "@/types"
import { StatusBadge } from "./trainingFormat"

/** Tabla «por fuente» de stats.json si viene como {fuente: {campo: número}}. */
export function statsTable(stats: Record<string, unknown> | null): { columns: string[]; rows: [string, Record<string, unknown>][] } | null {
  const bySource = (stats?.by_source ?? stats?.sources ?? null) as Record<string, unknown> | null
  if (!bySource || typeof bySource !== "object" || Array.isArray(bySource)) return null
  const rows = Object.entries(bySource).filter(([, v]) => v && typeof v === "object" && !Array.isArray(v)) as [string, Record<string, unknown>][]
  const columns = [...new Set(rows.flatMap(([, v]) => Object.keys(v).filter((k) => typeof v[k] === "number")))]
  return rows.length && columns.length ? { columns, rows } : null
}

function DatasetCard({ dataset, onChanged }: { dataset: TrainingDataset; onChanged: () => void }) {
  const [log, setLog] = useState<string[] | null>(null)
  const [sample, setSample] = useState<Record<string, unknown>[] | null>(null)
  const [confirm, setConfirm] = useState(false)
  const building = dataset.status === "building"
  const table = statsTable(dataset.stats)

  useEffect(() => {
    if (!building || log === null) return
    const timer = window.setInterval(() => {
      api.training.datasets.log(dataset.id, 100).then((r) => setLog(r.lines)).catch(() => undefined)
    }, 5000)
    return () => window.clearInterval(timer)
  }, [building, dataset.id, log])

  const build = async () => {
    try {
      await api.training.datasets.build(dataset.id)
      toast.success("Construyendo el dataset")
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo construir")
    }
  }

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
            <p className="text-xs text-blue-300">{Object.entries(dataset.progress).map(([k, v]) => `${k}: ${String(v)}`).join(" · ")}</p>
          )}
        </div>
        <div className="flex gap-2">
          {!building && (
            <button type="button" onClick={() => void build()} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
              <Hammer size={12} /> {dataset.status === "ready" ? "Reconstruir" : "Construir"}
            </button>
          )}
          {!building && (
            <button type="button" onClick={() => setConfirm(true)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
              <Trash2 size={12} /> Borrar
            </button>
          )}
        </div>
      </div>
      {dataset.error && <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-md bg-red-500/10 p-2 text-xs text-red-200">{dataset.error}</pre>}
      {table ? (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-muted-foreground">
                <th className="px-2 py-1">Fuente</th>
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
      ) : dataset.stats ? (
        <details>
          <summary className="cursor-pointer text-xs text-muted-foreground">Estadísticas</summary>
          <pre className="mt-1 max-h-60 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(dataset.stats, null, 2)}</pre>
        </details>
      ) : null}
      <div className="flex flex-wrap gap-3 text-xs">
        <details onToggle={(e) => (e.target as HTMLDetailsElement).open && api.training.datasets.log(dataset.id, 200).then((r) => setLog(r.lines)).catch(() => setLog([]))}>
          <summary className="cursor-pointer text-muted-foreground">Log</summary>
          <pre className="mt-1 max-h-60 max-w-full overflow-auto rounded-md bg-black/40 p-2 text-[11px] leading-tight">{(log ?? []).join("\n")}</pre>
        </details>
        {dataset.status === "ready" && (
          <details onToggle={(e) => (e.target as HTMLDetailsElement).open && sample === null && api.training.datasets.sample(dataset.id, 3).then((r) => setSample(r.examples)).catch(() => setSample([]))}>
            <summary className="cursor-pointer text-muted-foreground">Ejemplos</summary>
            <pre className="mt-1 max-h-80 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(sample ?? [], null, 2)}</pre>
          </details>
        )}
        <details>
          <summary className="cursor-pointer text-muted-foreground">Receta</summary>
          <pre className="mt-1 max-h-80 overflow-auto rounded-md bg-muted/30 p-2 text-[11px]">{JSON.stringify(dataset.recipe, null, 2)}</pre>
        </details>
      </div>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Borrar el dataset"
        description="Se borran sus ficheros. Los entrenamientos que lo usaron conservan su copia."
        variant="danger"
        confirmLabel="Borrar"
        onConfirm={() => void api.training.datasets.remove(dataset.id).then(onChanged).catch((e: unknown) => toast.error(e instanceof Error ? e.message : "Error"))}
      />
    </div>
  )
}

function NewDatasetDialog({ open, onOpenChange, onCreated }: { open: boolean; onOpenChange: (o: boolean) => void; onCreated: () => void }) {
  const [recipes, setRecipes] = useState<TrainingRecipe[]>([])
  const [key, setKey] = useState("")
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [text, setText] = useState("{}")
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (!open) return
    api.training
      .recipes()
      .then((list) => {
        setRecipes(list)
        if (list[0]) {
          setKey(list[0].key)
          setName(list[0].key)
          setText(JSON.stringify(list[0].recipe, null, 2))
        }
      })
      .catch(() => setRecipes([]))
  }, [open])

  const pick = (value: string) => {
    setKey(value)
    const found = recipes.find((r) => r.key === value)
    if (found) {
      setName(found.key)
      setText(JSON.stringify(found.recipe, null, 2))
    }
  }

  const submit = async () => {
    let recipe: Record<string, unknown>
    try {
      recipe = JSON.parse(text) as Record<string, unknown>
    } catch {
      toast.error("La receta no es JSON válido")
      return
    }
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
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-2xl -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
          <Dialog.Title className="text-lg font-semibold">Nuevo dataset</Dialog.Title>
          <Dialog.Description className="mt-1 text-sm text-muted-foreground">
            Se descargan las fuentes de la receta, se normalizan al formato OpenAI, se deduplican y se quita lo que
            coincida con BFCL. Las fuentes y sus licencias están en docs/training/DATASETS.md.
          </Dialog.Description>
          <div className="mt-4 space-y-3">
            <div>
              <span className="mb-1 block text-xs font-medium text-muted-foreground">Partir de</span>
              <StyledSelect value={key} onValueChange={pick} placeholder="Sin recetas de serie" options={recipes.map((r) => ({ value: r.key, label: r.key }))} />
            </div>
            <input className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm" placeholder="Nombre" value={name} onChange={(e) => setName(e.target.value)} />
            <input className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm" placeholder="Descripción (opcional)" value={description} onChange={(e) => setDescription(e.target.value)} />
            <textarea className="h-72 w-full rounded-md border border-border bg-background p-2 font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} spellCheck={false} />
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
