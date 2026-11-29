import { useState, type FormEvent } from "react"
import { Pencil, Plus, Trash2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { useIsAdmin } from "@/hooks/useAuth"
import type { BenchmarkProvider, BenchmarkProviders } from "@/types"

const FIELD = "block w-full rounded-md border border-border bg-background px-2 py-1.5"
const BUTTON = "inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 hover:bg-muted disabled:opacity-50"
export const ENVIRONMENT_PROVIDER = "environment"

export function BenchmarkProviderFields({
  data, value, onChange, onSaved,
}: {
  data: BenchmarkProviders
  value: string
  onChange: (id: string) => void
  onSaved: () => Promise<void>
}) {
  const canManage = useIsAdmin()
  const [form, setForm] = useState<{ id: string | null; name: string; url: string; key: string } | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const options = data.providers
  const selected = options.find(item => item.id === value)
  const missing = value && value !== ENVIRONMENT_PROVIDER && !selected

  const edit = (provider?: BenchmarkProvider) => {
    setRemoving(null)
    setForm({ id: provider?.id ?? null, name: provider?.name ?? "", url: provider?.chatUrl ?? "", key: "" })
  }

  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (!form) return
    setBusy(true)
    try {
      const provider = await api.benchmarks.providers.save(form.id, {
        name: form.name.trim(), chat_url: form.url.trim(), api_key: form.key.trim() || undefined,
      })
      setForm(null)
      await onSaved()
      onChange(provider.id)
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo guardar el proveedor")
    } finally {
      setBusy(false)
    }
  }

  const remove = async (id: string) => {
    setBusy(true)
    try {
      await api.benchmarks.providers.remove(id)
      setRemoving(null)
      onChange("")
      await onSaved()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo eliminar el proveedor")
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="space-y-3 rounded-lg border border-border p-3 text-sm">
      <label className="block space-y-1">
        <span className="font-medium">Proveedor API</span>
        <select className={FIELD} disabled={busy} value={value} onChange={event => {
          onChange(event.target.value)
          setForm(null)
          setRemoving(null)
        }}>
          <option value="">Selecciona un proveedor</option>
          {data.environmentProvider && <option value={ENVIRONMENT_PROVIDER}>Proveedor del entorno</option>}
          {options.map(provider => <option key={provider.id} value={provider.id}>{provider.name}</option>)}
          {missing && <option value={value} disabled>Proveedor eliminado</option>}
        </select>
      </label>
      {canManage && <div className="flex flex-wrap gap-2">
        <button type="button" disabled={busy} className={BUTTON} onClick={() => edit()}><Plus size={14} /> Añadir proveedor</button>
        {selected && <>
          <button type="button" disabled={busy} className={BUTTON} onClick={() => edit(selected)}><Pencil size={14} /> Editar</button>
          <button type="button" disabled={busy} className={BUTTON} onClick={() => { setForm(null); setRemoving(selected.id) }}><Trash2 size={14} /> Eliminar</button>
        </>}
      </div>}
      {removing && <div className="flex flex-wrap items-center gap-2">
        <span>¿Eliminar {selected?.name}?</span>
        <button type="button" disabled={busy} className={BUTTON} onClick={() => void remove(removing)}>Confirmar</button>
        <button type="button" disabled={busy} className={BUTTON} onClick={() => setRemoving(null)}>Cancelar</button>
      </div>}
      {form && <form onSubmit={save} className="space-y-2 border-t border-border pt-3">
        <label className="block space-y-1">Nombre
          <input className={FIELD} required maxLength={120} value={form.name} onChange={event => setForm({ ...form, name: event.target.value })} />
        </label>
        <label className="block space-y-1">URL base o endpoint de chat completions
          <input className={FIELD} type="url" required placeholder="https://proveedor.example/v1" value={form.url} onChange={event => setForm({ ...form, url: event.target.value })} />
        </label>
        <label className="block space-y-1">API key
          <input className={FIELD} type="password" autoComplete="new-password" required={!form.id || form.url.trim() !== selected?.chatUrl} value={form.key} onChange={event => setForm({ ...form, key: event.target.value })} placeholder={form.id ? "Dejar vacía para conservarla" : undefined} />
        </label>
        <div className="flex gap-2">
          <button type="submit" className={BUTTON} disabled={busy}>Guardar proveedor</button>
          <button type="button" className={BUTTON} disabled={busy} onClick={() => setForm(null)}>Cancelar</button>
        </div>
      </form>}
    </section>
  )
}
