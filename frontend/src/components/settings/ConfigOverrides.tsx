import { useCallback, useEffect, useState } from "react"
import { RotateCcw, SlidersHorizontal } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { SectionCard, StatusChip } from "@/components/common/SectionCard"
import type { ConfigOverride } from "@/types"

function show(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—"
  if (typeof value === "object") return JSON.stringify(value)
  return String(value)
}

/**
 * Settings saved from the panel. They are stored in the database and win over
 * .env at every start, which is invisible otherwise: a value changed in .env
 * afterwards does nothing. Each row shows what .env (or the code default)
 * would give and lets the admin go back to it.
 */
export function ConfigOverrides({ onReset }: { onReset?: () => void }) {
  const [rows, setRows] = useState<ConfigOverride[] | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      setRows(await api.config.overrides())
    } catch {
      setRows(null) // not an admin, or an older server: hide the card
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  if (rows === null) return null

  const reset = async (row: ConfigOverride) => {
    setBusy(row.key)
    try {
      const out = await api.config.resetOverride(row.key)
      toast.success(`${row.key}: vuelve a ${show(out.value)} (${out.source === "env" ? "de .env" : "por defecto"})`)
      await load()
      onReset?.()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo restablecer")
    } finally {
      setBusy(null)
    }
  }

  const changed = rows.filter((row) => show(row.value) !== show(row.fallback)).length

  return (
    <SectionCard
      testId="config-overrides"
      icon={SlidersHorizontal}
      tone="amber"
      title="Ajustes cambiados desde el panel"
      description={
        <>
          Lo que se ha cambiado en esta página, en Backends o en Federación se guarda en la base de datos y{" "}
          <strong>manda sobre <code>.env</code></strong> en cada arranque: cambiar esos valores en{" "}
          <code>.env</code> no tiene efecto mientras estén aquí. «Volver al original» quita el cambio y vuelve a usar
          el de <code>.env</code> (o <code>docker-compose.yml</code>) o el valor por defecto. Referencia de todas las
          variables: <code>docs/CONFIG.md</code>.
        </>
      }
      actions={
        <StatusChip tone={rows.length ? "warn" : "idle"}>
          {rows.length === 0
            ? "ninguno"
            : `${rows.length} cambiado${rows.length === 1 ? "" : "s"}${changed < rows.length ? ` · ${rows.length - changed} igual al original` : ""}`}
        </StatusChip>
      }
    >
      {rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          Ningún ajuste cambiado: todo sale de <code>.env</code> o de los valores por defecto.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted-foreground">
              <tr>
                <th className="py-1 pr-3 font-medium">Ajuste</th>
                <th className="py-1 pr-3 font-medium">Valor ahora (cambiado)</th>
                <th className="py-1 pr-3 font-medium">Valor original</th>
                <th className="py-1 pr-3 font-medium">Dónde se cambia</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => {
                const same = show(row.value) === show(row.fallback)
                return (
                  <tr key={row.key} className="border-t border-border/60">
                    <td className="py-1.5 pr-3 font-mono text-xs">{row.key.toUpperCase()}</td>
                    <td className="py-1.5 pr-3 font-mono text-xs text-foreground">{show(row.value)}</td>
                    <td className="py-1.5 pr-3 font-mono text-xs text-muted-foreground">
                      {show(row.fallback)}{" "}
                      <span className="font-sans">({row.fallbackSource === "env" ? "de .env" : "por defecto"})</span>
                      {same && <span className="font-sans text-emerald-400"> · igual</span>}
                    </td>
                    <td className="py-1.5 pr-3 text-xs text-muted-foreground">{row.location}</td>
                    <td className="py-1.5 text-right">
                      {row.resettable ? (
                        <button
                          type="button"
                          disabled={busy === row.key}
                          onClick={() => void reset(row)}
                          aria-label={`Volver al original ${row.key}`}
                          className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-border px-2 py-1 text-xs hover:bg-muted disabled:opacity-50"
                        >
                          <RotateCcw size={12} />
                          Volver al original
                        </button>
                      ) : (
                        <span className="text-xs text-muted-foreground">se cambia en su página</span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </SectionCard>
  )
}
