import { useEffect, useRef, useState } from "react"
import { Loader2, Pencil } from "lucide-react"
import { toast } from "sonner"

/** Longitud máxima del nombre (igual que el backend). */
export const MAX_NAME_LENGTH = 120

/**
 * Nombre editable en el sitio: lápiz para editar, Intro guarda y Esc cancela.
 * ``onSave`` recibe el nombre ya recortado (1–120 caracteres).
 */
export function InlineName({
  value,
  placeholder,
  ariaLabel,
  onSave,
  className = "",
  children,
}: {
  value: string
  /** Texto de la caja vacía. */
  placeholder?: string
  /** Para el botón del lápiz y la caja («Cambiar el nombre de…»). */
  ariaLabel: string
  onSave: (name: string) => Promise<void>
  className?: string
  /** Lo que se ve cuando no se edita (por defecto, ``value``). */
  children?: React.ReactNode
}) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(value)
  const [saving, setSaving] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (editing) inputRef.current?.select()
  }, [editing])

  const start = () => {
    setDraft(value)
    setEditing(true)
  }

  const save = async () => {
    const name = draft.trim()
    if (!name) {
      toast.error("El nombre no puede quedar vacío")
      return
    }
    if (name === value) {
      setEditing(false)
      return
    }
    setSaving(true)
    try {
      await onSave(name)
      setEditing(false)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo cambiar el nombre")
    } finally {
      setSaving(false)
    }
  }

  if (editing) {
    return (
      <span className={`inline-flex items-center gap-1 ${className}`}>
        <input
          ref={inputRef}
          value={draft}
          maxLength={MAX_NAME_LENGTH}
          disabled={saving}
          placeholder={placeholder}
          aria-label={ariaLabel}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault()
              void save()
            } else if (e.key === "Escape") {
              e.preventDefault()
              setEditing(false)
            }
          }}
          className="min-w-0 flex-1 rounded-md border border-border bg-background px-2 py-0.5 text-sm font-normal"
        />
        {saving ? (
          <Loader2 size={12} className="animate-spin text-muted-foreground" />
        ) : (
          <span className="whitespace-nowrap text-[11px] font-normal text-muted-foreground">Intro guarda · Esc cancela</span>
        )}
      </span>
    )
  }
  return (
    <span className={`inline-flex min-w-0 items-center gap-1 ${className}`}>
      {children ?? value}
      <button type="button" onClick={start} aria-label={ariaLabel} title="Cambiar el nombre" className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground">
        <Pencil size={12} />
      </button>
    </span>
  )
}
