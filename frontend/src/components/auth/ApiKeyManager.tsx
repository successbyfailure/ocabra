import { useEffect, useMemo, useState } from "react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { keySubtreeIds, orderKeysAsTree } from "@/lib/apiKeyTree"
import { formatDate } from "@/lib/format"
import { useAuthStore } from "@/stores/authStore"
import type { ApiKey, ApiKeyRequestClass, UserRole } from "@/types"
import { MaxRoleBadge, MaxRolePicker } from "./MaxRolePicker"
import { ScopesBadge, ScopesEditor, ScopesPicker } from "./ScopesPicker"
import { RequestClassPicker, requestClassLabel } from "./RequestClassPicker"

function keyStatus(key: ApiKey): "active" | "revoked" | "expired" {
  if (key.isRevoked) return "revoked"
  if (key.expiresAt && new Date(key.expiresAt) < new Date()) return "expired"
  return "active"
}

function StatusBadge({ status }: { status: "active" | "revoked" | "expired" }) {
  if (status === "active") {
    return (
      <span className="inline-flex items-center rounded-full bg-green-500/15 px-2 py-0.5 text-xs font-medium text-green-600 dark:text-green-400">
        Activa
      </span>
    )
  }
  if (status === "expired") {
    return (
      <span className="inline-flex items-center rounded-full bg-orange-500/15 px-2 py-0.5 text-xs font-medium text-orange-600 dark:text-orange-400">
        Expirada
      </span>
    )
  }
  return (
    <span className="inline-flex items-center rounded-full bg-red-500/15 px-2 py-0.5 text-xs font-medium text-red-600 dark:text-red-400">
      Revocada
    </span>
  )
}

const EXPIRY_OPTIONS: { label: string; days: number | null }[] = [
  { label: "30 días", days: 30 },
  { label: "3 meses", days: 90 },
  { label: "6 meses (por defecto)", days: 180 },
  { label: "1 año", days: 365 },
  { label: "Sin caducidad", days: null },
]

interface NewKeyDialogProps {
  onClose: () => void
  onCreated: (key: ApiKey & { key: string }) => void
}

function NewKeyDialog({ onClose, onCreated }: NewKeyDialogProps) {
  const [name, setName] = useState("")
  const [expiryDays, setExpiryDays] = useState<number | null>(180)
  const [requestClass, setRequestClass] = useState<ApiKeyRequestClass>("interactive")
  const [maxRole, setMaxRole] = useState<UserRole | null>(null)
  const [scopes, setScopes] = useState<string[] | null>(null)
  const ownRole = useAuthStore((s) => s.user?.role) ?? "user"
  const [saving, setSaving] = useState(false)

  const handleCreate = async () => {
    const trimmed = name.trim()
    if (!trimmed) {
      toast.error("El nombre de la key es obligatorio")
      return
    }
    setSaving(true)
    try {
      const result = await api.auth.createKey(trimmed, expiryDays, requestClass, maxRole, scopes)
      onCreated(result)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo crear la API key")
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="max-h-[90vh] w-full max-w-md overflow-y-auto rounded-lg border border-border bg-card p-5 shadow-lg">
        <h2 className="mb-4 text-base font-semibold">Crear nueva API Key</h2>

        <div className="space-y-4">
          <label className="block text-sm">
            <span className="mb-1 block text-muted-foreground">Nombre</span>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="ej: Mi app local"
              autoFocus
              className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm focus:outline-none focus:ring-1 focus:ring-ring"
            />
          </label>

          <fieldset className="block text-sm">
            <legend className="mb-2 text-muted-foreground">Caducidad</legend>
            <div className="space-y-1.5">
              {EXPIRY_OPTIONS.map((opt) => (
                <label key={String(opt.days)} className="flex items-center gap-2">
                  <input
                    type="radio"
                    name="expiry"
                    checked={expiryDays === opt.days}
                    onChange={() => setExpiryDays(opt.days)}
                    className="accent-primary"
                  />
                  <span>{opt.label}</span>
                </label>
              ))}
            </div>
          </fieldset>

          <RequestClassPicker value={requestClass} onChange={setRequestClass} />
          <MaxRolePicker owner={ownRole} value={maxRole} onChange={setMaxRole} />
          <ScopesPicker value={scopes} onChange={setScopes} />
        </div>

        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            disabled={saving}
            className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
          >
            Cancelar
          </button>
          <button
            type="button"
            onClick={() => void handleCreate()}
            disabled={saving}
            className="rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-60"
          >
            {saving ? "Creando..." : "Crear"}
          </button>
        </div>
      </div>
    </div>
  )
}

interface CreatedKeyDialogProps {
  keyValue: string
  onClose: () => void
}

function CreatedKeyDialog({ keyValue, onClose }: CreatedKeyDialogProps) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(keyValue)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      toast.error("No se pudo copiar al portapapeles")
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="w-full max-w-md rounded-lg border border-border bg-card p-5 shadow-lg">
        <h2 className="mb-3 text-base font-semibold">API Key creada</h2>

        <div className="mb-4 rounded-md border border-orange-400 bg-orange-500/10 p-3">
          <p className="mb-2 text-sm font-medium text-orange-600 dark:text-orange-400">
            Copia esta key ahora. No se volverá a mostrar.
          </p>
          <code className="block break-all rounded bg-background px-2 py-1.5 text-xs font-mono">
            {keyValue}
          </code>
        </div>

        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
          >
            {copied ? "Copiado!" : "Copiar al portapapeles"}
          </button>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90"
          >
            Cerrar
          </button>
        </div>
      </div>
    </div>
  )
}

interface RevokeConfirmDialogProps {
  keyName: string
  /** Claves que cuelgan de esta: se revocan con ella. */
  descendants: number
  onConfirm: () => void
  onCancel: () => void
  revoking: boolean
}

function RevokeConfirmDialog({ keyName, descendants, onConfirm, onCancel, revoking }: RevokeConfirmDialogProps) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
      <div className="w-full max-w-sm rounded-lg border border-border bg-card p-5 shadow-lg">
        <h2 className="mb-2 text-base font-semibold">Revocar API Key</h2>
        <p className="mb-4 text-sm text-muted-foreground">
          ¿Seguro que quieres revocar la key <strong>{keyName}</strong>? Esta acción no se puede deshacer.
        </p>
        {descendants > 0 && (
          <p className="mb-4 text-sm text-amber-300">
            También se revocarán las {descendants} key(s) que se crearon con ella (y las que crearon esas).
          </p>
        )}
        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            disabled={revoking}
            className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
          >
            Cancelar
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={revoking}
            className="rounded-md bg-destructive px-3 py-1.5 text-sm font-medium text-destructive-foreground hover:bg-destructive/90 disabled:opacity-60"
          >
            {revoking ? "Revocando..." : "Revocar"}
          </button>
        </div>
      </div>
    </div>
  )
}

export function ApiKeyManager() {
  const [keys, setKeys] = useState<ApiKey[]>([])
  const [loading, setLoading] = useState(true)
  const [showNewDialog, setShowNewDialog] = useState(false)
  const [createdKey, setCreatedKey] = useState<string | null>(null)
  const [revokingId, setRevokingId] = useState<string | null>(null)
  const [confirmRevokeKey, setConfirmRevokeKey] = useState<ApiKey | null>(null)
  const [editingScopesKey, setEditingScopesKey] = useState<ApiKey | null>(null)
  const [showPurge, setShowPurge] = useState(false)
  const [purging, setPurging] = useState(false)

  const revokedCount = keys.filter((k) => keyStatus(k) === "revoked").length
  const rows = useMemo(() => orderKeysAsTree(keys), [keys])
  const keyNames = useMemo(() => new Map(keys.map((k) => [k.id, k.name])), [keys])

  const loadKeys = async () => {
    try {
      const data = await api.auth.listKeys()
      setKeys(data)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudieron cargar las API keys")
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadKeys()
  }, [])

  const handleCreated = (result: ApiKey & { key: string }) => {
    setShowNewDialog(false)
    setKeys((prev) => [result, ...prev])
    setCreatedKey(result.key)
  }

  const handlePurge = async () => {
    setPurging(true)
    try {
      const res = await api.auth.purgeRevokedKeys()
      setKeys((prev) => prev.filter((k) => keyStatus(k) !== "revoked"))
      toast.success(`${res.deleted} key(s) revocada(s) eliminada(s)`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudieron limpiar las keys revocadas")
    } finally {
      setPurging(false)
      setShowPurge(false)
    }
  }

  const handleRevoke = async () => {
    if (!confirmRevokeKey) return
    setRevokingId(confirmRevokeKey.id)
    try {
      await api.auth.revokeKey(confirmRevokeKey.id)
      // La revocación va en cascada: cae también toda su descendencia.
      setKeys((prev) => {
        const gone = keySubtreeIds(prev, confirmRevokeKey.id)
        return prev.map((k) => (gone.has(k.id) ? { ...k, isRevoked: true } : k))
      })
      toast.success("API key revocada")
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo revocar la key")
    } finally {
      setRevokingId(null)
      setConfirmRevokeKey(null)
    }
  }

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-base font-semibold">API Keys</h2>
        <div className="flex items-center gap-2">
          {revokedCount > 0 && (
            <button
              type="button"
              onClick={() => setShowPurge(true)}
              className="rounded-md border border-destructive/40 px-3 py-1.5 text-sm text-destructive hover:bg-destructive/10"
            >
              Limpiar revocadas ({revokedCount})
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowNewDialog(true)}
            className="rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90"
          >
            Crear nueva key
          </button>
        </div>
      </div>

      {loading ? (
        <div className="space-y-2">
          {Array.from({ length: 3 }).map((_, i) => (
            <div key={`api-key-skel-${i}`} className="h-12 animate-pulse rounded-lg bg-muted" />
          ))}
        </div>
      ) : keys.length === 0 ? (
        <p className="text-sm text-muted-foreground">No tienes API keys. Crea una para empezar.</p>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full text-sm">
            <thead className="bg-muted/50">
              <tr>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Nombre</th>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Prefijo</th>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Expira</th>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Último uso</th>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Estado</th>
                <th className="px-3 py-2 text-left font-medium text-muted-foreground">Acciones</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ key, depth, descendants }) => {
                const status = keyStatus(key)
                const parentName = key.parentKeyId ? keyNames.get(key.parentKeyId) : undefined
                return (
                  <tr key={key.id} className="border-t border-border">
                    <td className="px-3 py-2 font-medium" style={depth > 0 ? { paddingLeft: `${0.75 + depth * 1.25}rem` } : undefined}>
                      {depth > 0 && (
                        <span className="mr-1 text-muted-foreground" title={`Creada con la key «${parentName ?? "?"}»`}>
                          ↳
                        </span>
                      )}
                      {key.name}
                      {depth === 0 && key.parentKeyId && (
                        <span className="ml-2 rounded bg-muted px-1.5 py-0.5 text-[11px] font-normal text-muted-foreground" title="Creada con otra API key que ya no aparece en la lista">
                          hija
                        </span>
                      )}
                      {key.origin === "oidc_exchange" && (
                        <span className="ml-2 rounded bg-violet-500/15 px-1.5 py-0.5 text-[11px] font-normal text-violet-300" title="Creada por intercambio de token OIDC (p. ej. Fulcrum)">
                          OIDC
                        </span>
                      )}
                      {descendants > 0 && (
                        <span className="ml-2 rounded bg-sky-500/15 px-1.5 py-0.5 text-[11px] font-normal text-sky-300" title="Keys creadas con esta (p. ej. una por contenedor). Revocarla las revoca a todas.">
                          {descendants} hija{descendants === 1 ? "" : "s"}
                        </span>
                      )}
                      <MaxRoleBadge value={key.maxRole} />
                      <ScopesBadge value={key.scopes} />
                      {key.requestClass === "background" && (
                        <span className="ml-2 rounded bg-amber-500/15 px-1.5 py-0.5 text-[11px] font-normal text-amber-300" title="Cede el turno a los usuarios y no expulsa modelos">
                          {requestClassLabel(key.requestClass)}
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 font-mono text-xs text-muted-foreground">
                      {key.keyPrefix}…
                    </td>
                    <td className="px-3 py-2 text-muted-foreground">{formatDate(key.expiresAt)}</td>
                    <td className="px-3 py-2 text-muted-foreground">{formatDate(key.lastUsedAt)}</td>
                    <td className="px-3 py-2">
                      <StatusBadge status={status} />
                    </td>
                    <td className="px-3 py-2">
                      {status === "active" ? (
                        <div className="flex gap-1.5">
                        <button
                          type="button"
                          onClick={() => setEditingScopesKey(key)}
                          className="rounded-md border border-border px-2 py-0.5 text-xs hover:bg-muted"
                          title="Cambiar a qué endpoints puede llamar la clave"
                        >
                          Alcance
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmRevokeKey(key)}
                          disabled={revokingId === key.id}
                          className="rounded-md border border-destructive/40 px-2 py-0.5 text-xs text-destructive hover:bg-destructive/10 disabled:opacity-60"
                        >
                          Revocar
                        </button>
                        </div>
                      ) : (
                        <span className="text-xs text-muted-foreground">—</span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

      {showNewDialog && (
        <NewKeyDialog
          onClose={() => setShowNewDialog(false)}
          onCreated={handleCreated}
        />
      )}

      {createdKey !== null && (
        <CreatedKeyDialog
          keyValue={createdKey}
          onClose={() => setCreatedKey(null)}
        />
      )}

      {editingScopesKey !== null && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
          <div className="max-h-[90vh] w-full max-w-md overflow-y-auto rounded-lg border border-border bg-card p-5 shadow-lg">
            <h2 className="mb-3 text-base font-semibold">Alcance de «{editingScopesKey.name}»</h2>
            <ScopesEditor
              initial={editingScopesKey.scopes ?? null}
              onCancel={() => setEditingScopesKey(null)}
              onSave={async (scopes) => {
                try {
                  const updated = await api.auth.setKeyScopes(editingScopesKey.id, scopes)
                  setKeys((prev) => prev.map((k) => (k.id === editingScopesKey.id ? { ...k, scopes: updated.scopes } : k)))
                  toast.success("Alcance de la key actualizado")
                  setEditingScopesKey(null)
                } catch (err) {
                  toast.error(err instanceof Error ? err.message : "No se pudo cambiar el alcance")
                }
              }}
            />
          </div>
        </div>
      )}

      {confirmRevokeKey !== null && (
        <RevokeConfirmDialog
          keyName={confirmRevokeKey.name}
          descendants={keySubtreeIds(keys, confirmRevokeKey.id).size - 1}
          onConfirm={() => void handleRevoke()}
          onCancel={() => setConfirmRevokeKey(null)}
          revoking={revokingId === confirmRevokeKey.id}
        />
      )}

      {showPurge && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
          <div className="w-full max-w-sm rounded-lg border border-border bg-card p-5 shadow-lg">
            <h2 className="mb-2 text-base font-semibold">Limpiar API keys revocadas</h2>
            <p className="mb-4 text-sm text-muted-foreground">
              Se eliminarán permanentemente <strong>{revokedCount}</strong> key(s) revocada(s). Esta acción no
              se puede deshacer.
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowPurge(false)}
                disabled={purging}
                className="rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
              >
                Cancelar
              </button>
              <button
                type="button"
                onClick={() => void handlePurge()}
                disabled={purging}
                className="rounded-md bg-destructive px-3 py-1.5 text-sm font-medium text-destructive-foreground hover:bg-destructive/90 disabled:opacity-60"
              >
                {purging ? "Limpiando…" : "Eliminar revocadas"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
