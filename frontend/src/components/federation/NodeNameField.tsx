import { useEffect, useRef, useState } from "react"
import { Check, Loader2 } from "lucide-react"

const AUTOSAVE_MS = 1000

type SaveState = "idle" | "dirty" | "saving" | "saved" | "error"

/**
 * Name of this node, saved on its own: a second after you stop typing, when
 * the field loses focus, or with Enter. There used to be a small «Guardar»
 * button that only showed up after a change and was easy to miss, so a
 * renamed node often kept its old name.
 */
export function NodeNameField({
  savedName,
  onSave,
}: {
  savedName: string
  onSave: (name: string) => Promise<boolean>
}) {
  const [value, setValue] = useState(savedName)
  const [state, setState] = useState<SaveState>("idle")
  const timer = useRef<number | null>(null)
  const editing = useRef(false)

  // Follow the server's value unless the user is mid-edit.
  useEffect(() => {
    if (!editing.current) setValue(savedName)
  }, [savedName])

  useEffect(() => () => {
    if (timer.current) window.clearTimeout(timer.current)
  }, [])

  const save = async (next: string) => {
    if (timer.current) {
      window.clearTimeout(timer.current)
      timer.current = null
    }
    const name = next.trim()
    if (!name || name === savedName) {
      editing.current = false
      setState("idle")
      return
    }
    setState("saving")
    const ok = await onSave(name)
    editing.current = false
    setState(ok ? "saved" : "error")
    if (ok) window.setTimeout(() => setState((s) => (s === "saved" ? "idle" : s)), 2500)
  }

  return (
    <div className="flex items-center gap-2">
      <label htmlFor="federation-node-name" className="text-xs text-muted-foreground">
        Nombre de este nodo
      </label>
      <input
        id="federation-node-name"
        className="w-44 rounded-md border border-border bg-background px-2 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-primary/50"
        value={value}
        onChange={(e) => {
          const next = e.target.value
          editing.current = true
          setValue(next)
          setState("dirty")
          if (timer.current) window.clearTimeout(timer.current)
          timer.current = window.setTimeout(() => void save(next), AUTOSAVE_MS)
        }}
        onBlur={() => void save(value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") void save(value)
          if (e.key === "Escape") {
            if (timer.current) window.clearTimeout(timer.current)
            editing.current = false
            setValue(savedName)
            setState("idle")
          }
        }}
        placeholder="mi-ocabra"
      />
      <span className="min-w-[5.5rem] text-xs" aria-live="polite" data-testid="node-name-status">
        {state === "dirty" && <span className="text-muted-foreground">sin guardar…</span>}
        {state === "saving" && (
          <span className="inline-flex items-center gap-1 text-muted-foreground">
            <Loader2 size={12} className="animate-spin" /> Guardando…
          </span>
        )}
        {state === "saved" && (
          <span className="inline-flex items-center gap-1 text-emerald-400">
            <Check size={12} /> Guardado
          </span>
        )}
        {state === "error" && <span className="text-destructive">No se pudo guardar</span>}
      </span>
    </div>
  )
}
