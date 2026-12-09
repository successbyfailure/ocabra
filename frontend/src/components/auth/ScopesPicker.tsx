import { useEffect, useState } from "react"
import { api } from "@/api/client"
import type { ApiKeyScopeCatalog } from "@/types"

/**
 * Atajos de scopes. Tienen que coincidir con PRESETS de
 * backend/ocabra/core/api_key_scopes.py (sirven también para reconocerlos en
 * los listados sin pedir el catálogo).
 */
export const SCOPE_PRESETS: Record<string, string[]> = {
  read_only: ["read"],
  inference: ["models:read", "chat", "embeddings", "audio", "images", "video"],
}

type Mode = "all" | "read_only" | "inference" | "custom"

const MODES: { value: Mode; label: string; hint: string }[] = [
  { value: "all", label: "Sin límite", hint: "Todo lo que permita el rol de la clave." },
  { value: "read_only", label: "Solo lectura", hint: "Cualquier GET: listar modelos, consultar ficheros, lotes, estado… No genera ni cambia nada." },
  { value: "inference", label: "Solo inferencia", hint: "Listar modelos y generar (chat, embeddings, audio, imágenes, vídeo). Sin ficheros, lotes ni administración." },
  { value: "custom", label: "Personalizado", hint: "Elige los grupos de endpoints o escribe endpoints concretos." },
]

function sameSet(a: string[], b: string[]): boolean {
  return a.length === b.length && [...a].sort().join("\n") === [...b].sort().join("\n")
}

function modeOf(value: string[] | null): Mode {
  if (value === null) return "all"
  if (sameSet(value, SCOPE_PRESETS.read_only)) return "read_only"
  if (sameSet(value, SCOPE_PRESETS.inference)) return "inference"
  return "custom"
}

const isRule = (s: string) => s.includes(" ")

let catalogCache: Promise<ApiKeyScopeCatalog> | null = null
function loadCatalog(): Promise<ApiKeyScopeCatalog> {
  catalogCache ??= api.auth.listScopes().catch((e: unknown) => {
    catalogCache = null
    throw e
  })
  return catalogCache
}

/** Texto corto para los listados; null si la clave no tiene límite. */
export function scopesSummary(value: string[] | null | undefined): string | null {
  if (value === null || value === undefined) return null
  if (value.length === 0) return "sin permisos"
  if (sameSet(value, SCOPE_PRESETS.read_only)) return "solo lectura"
  if (sameSet(value, SCOPE_PRESETS.inference)) return "solo inferencia"
  return value.length === 1 ? `solo ${value[0]}` : `${value.length} permisos`
}

/** Etiqueta para los listados de claves con scopes. */
export function ScopesBadge({ value }: { value: string[] | null | undefined }) {
  const label = scopesSummary(value)
  if (!label) return null
  return (
    <span
      className="ml-2 rounded bg-violet-500/15 px-1.5 py-0.5 text-[11px] font-normal text-violet-300"
      title={`Solo puede llamar a: ${(value ?? []).join(", ") || "nada (salvo /ocabra/auth/me)"}`}
      data-testid="scopes-badge"
    >
      {label}
    </span>
  )
}

/**
 * A qué endpoints puede llamar una API key. ``null`` = sin límite (todo lo
 * que permita su rol); una lista = solo lo que cubran esos scopes.
 */
export function ScopesPicker({
  value,
  onChange,
  name = "scopes",
}: {
  value: string[] | null
  onChange: (v: string[] | null) => void
  name?: string
}) {
  const [mode, setMode] = useState<Mode>(() => modeOf(value))
  const [catalog, setCatalog] = useState<ApiKeyScopeCatalog | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [rulesText, setRulesText] = useState(() => (value ?? []).filter(isRule).join("\n"))

  useEffect(() => {
    if (mode !== "custom" || catalog) return
    loadCatalog()
      .then(setCatalog)
      .catch((e: unknown) => setLoadError(e instanceof Error ? e.message : "No se pudo cargar el catálogo"))
  }, [mode, catalog])

  const named = (value ?? []).filter((s) => !isRule(s))

  function pickMode(next: Mode) {
    setMode(next)
    if (next === "all") onChange(null)
    else if (next === "custom") onChange(value ?? [])
    else onChange([...SCOPE_PRESETS[next]])
  }

  function toggle(id: string, on: boolean) {
    const nextNamed = on ? [...named, id] : named.filter((s) => s !== id)
    onChange([...nextNamed, ...(value ?? []).filter(isRule)])
  }

  function changeRules(text: string) {
    setRulesText(text)
    const rules = text.split("\n").map((l) => l.trim().replace(/\s+/g, " ")).filter(Boolean)
    onChange([...named, ...rules])
  }

  return (
    <fieldset className="block text-sm" data-testid="scopes-picker">
      <legend className="mb-2 text-muted-foreground">Qué puede hacer la clave</legend>
      <div className="space-y-1.5">
        {MODES.map((opt) => (
          <label key={opt.value} className="flex items-start gap-2">
            <input
              type="radio"
              name={name}
              checked={mode === opt.value}
              onChange={() => pickMode(opt.value)}
              className="mt-1 accent-primary"
            />
            <span>
              {opt.label}
              <span className="block text-xs text-muted-foreground">{opt.hint}</span>
            </span>
          </label>
        ))}
      </div>

      {mode === "custom" && (
        <div className="mt-3 space-y-3 rounded-md border border-border p-3">
          {loadError && <p className="text-xs text-destructive">{loadError}</p>}
          {!catalog && !loadError && <p className="text-xs text-muted-foreground">Cargando…</p>}
          {catalog && (
            <div className="grid gap-1.5">
              {catalog.scopes.map((s) => (
                <label key={s.id} className="flex items-start gap-2">
                  <input
                    type="checkbox"
                    checked={named.includes(s.id)}
                    onChange={(e) => toggle(s.id, e.target.checked)}
                    className="mt-1 accent-primary"
                    aria-label={s.label}
                  />
                  <span>
                    {s.label} <code className="text-[11px] text-muted-foreground">{s.id}</code>
                    <span className="block text-xs text-muted-foreground">{s.description}</span>
                  </span>
                </label>
              ))}
            </div>
          )}
          <label className="block">
            <span className="mb-1 block text-xs text-muted-foreground">
              Endpoints concretos, uno por línea (p. ej. <code>POST /v1/chat/completions</code> o{" "}
              <code>GET /ocabra/stats/*</code>)
            </span>
            <textarea
              value={rulesText}
              onChange={(e) => changeRules(e.target.value)}
              rows={3}
              spellCheck={false}
              aria-label="Endpoints concretos"
              className="w-full rounded-md border border-border bg-background px-2 py-1.5 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-ring"
            />
          </label>
          {value !== null && value.length === 0 && (
            <p className="text-xs text-amber-400">Sin nada marcado, la clave no podrá llamar a ningún endpoint.</p>
          )}
        </div>
      )}
      <p className="mt-1.5 text-xs text-muted-foreground">
        Se suma al rol: la clave nunca podrá más de lo que permita su rol, aunque marques más.
      </p>
    </fieldset>
  )
}

/** Editor de los scopes de una clave existente (picker + Guardar/Cancelar). */
export function ScopesEditor({
  initial,
  onSave,
  onCancel,
  name,
}: {
  initial: string[] | null
  onSave: (scopes: string[] | null) => Promise<void>
  onCancel: () => void
  name?: string
}) {
  const [value, setValue] = useState<string[] | null>(initial)
  const [saving, setSaving] = useState(false)
  return (
    <div className="space-y-3">
      <ScopesPicker value={value} onChange={setValue} name={name} />
      <div className="flex justify-end gap-2">
        <button
          type="button"
          onClick={onCancel}
          disabled={saving}
          className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
        >
          Cancelar
        </button>
        <button
          type="button"
          disabled={saving}
          onClick={() => {
            setSaving(true)
            void onSave(value).finally(() => setSaving(false))
          }}
          className="rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60"
        >
          {saving ? "Guardando…" : "Guardar"}
        </button>
      </div>
    </div>
  )
}
