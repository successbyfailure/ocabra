import { useEffect, useState, type FormEvent } from "react"
import { RefreshCw, Search } from "lucide-react"
import { api } from "@/api/client"

export function BenchmarkProviderModels({
  provider, selected, onToggle, onAdd,
}: {
  provider: string
  selected: string[]
  onToggle: (id: string) => void
  onAdd: (ids: string[]) => void
}) {
  const [catalog, setCatalog] = useState<string[]>([])
  const [search, setSearch] = useState("")
  const [manual, setManual] = useState("")
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError("")
    api.benchmarks.providers.models(provider).then(({ models }) => {
      if (!cancelled) setCatalog(models)
    }).catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : "No se pudo leer el catálogo")
    }).finally(() => {
      if (!cancelled) setLoading(false)
    })
    return () => { cancelled = true }
  }, [provider, refresh])
  const filtered = catalog.filter(id => id.toLowerCase().includes(search.trim().toLowerCase()))
  const add = (event: FormEvent) => {
    event.preventDefault()
    onAdd(manual.split(",").map(id => id.trim()).filter(Boolean))
    setManual("")
  }
  return (
    <div className="space-y-2 text-sm">
      <div className="flex gap-2">
        <label className="relative flex-1">
          <Search size={14} className="absolute left-3 top-2.5 text-muted-foreground" />
          <input aria-label="Buscar modelos del proveedor" placeholder="Buscar modelos del proveedor…" value={search} onChange={e => setSearch(e.target.value)} className="w-full rounded-md border border-border bg-background py-2 pl-9 pr-3" />
        </label>
        <button type="button" className="rounded-md border border-border px-3 disabled:opacity-50" aria-label="Actualizar catálogo" onClick={() => setRefresh(n => n + 1)} disabled={loading}><RefreshCw size={14} /></button>
      </div>
      <div className="max-h-64 space-y-1 overflow-y-auto rounded-md border border-border p-2">
        {loading && <p role="status" className="px-1 text-muted-foreground">Consultando catálogo…</p>}
        {error && <p role="status" className="px-1 text-muted-foreground">{error}</p>}
        {!loading && !error && filtered.length === 0 && <p className="px-1 text-muted-foreground">No hay modelos disponibles para esta búsqueda.</p>}
        {filtered.map(id => <label key={id} className="flex items-center gap-2 rounded px-1 py-1 font-mono text-xs hover:bg-muted">
          <input type="checkbox" checked={selected.includes(id)} onChange={() => onToggle(id)} />
          {id}
        </label>)}
      </div>
      <form className="flex gap-2" onSubmit={add}>
        <input aria-label="IDs de modelos manuales" placeholder="Añadir IDs de modelo manualmente" value={manual} onChange={e => setManual(e.target.value)} className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-1.5" />
        <button type="submit" disabled={!manual.trim()} className="rounded-md border border-border px-3 disabled:opacity-50">Añadir</button>
      </form>
    </div>
  )
}
