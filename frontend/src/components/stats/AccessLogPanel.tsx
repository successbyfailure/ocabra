import { useEffect, useState } from "react"
import { ShieldCheck } from "lucide-react"
import { api } from "@/api/client"
import type { AccessLogPage } from "@/api/stats"
import { SectionCard } from "@/components/common/SectionCard"

interface Props {
  from: string
  to: string
}

const PAGE = 100

const EVENTS: Record<string, string> = {
  login: "Login",
  login_failed: "Login fallido",
  logout: "Logout",
  action: "Acción",
  page: "Página",
  websocket: "Conexión",
  service_start: "Arranque",
  denied: "Denegado",
}

const SERVICES: Record<string, string> = {
  comfyui: "ComfyUI",
  a1111: "A1111",
  trellis2: "TRELLIS.2",
  acestep: "ACE-Step",
  unsloth: "Unsloth",
}

function eventClass(event: string, status: number | null): string {
  if (event === "login_failed" || event === "denied" || (status !== null && status >= 400))
    return "text-destructive"
  if (event === "login" || event === "logout") return "text-sky-400"
  if (event === "service_start") return "text-amber-400"
  return "text-foreground"
}

/**
 * Estadísticas → Accesos (solo administradores): quién hizo qué y desde qué
 * IP real, en el panel y en los servicios interactivos (ComfyUI, A1111…).
 */
export function AccessLogPanel({ from, to }: Props) {
  const [username, setUsername] = useState("")
  const [ip, setIp] = useState("")
  const [source, setSource] = useState("")
  const [event, setEvent] = useState("")
  const [offset, setOffset] = useState(0)
  const [data, setData] = useState<AccessLogPage | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setOffset(0)
  }, [from, to, username, ip, source, event])

  useEffect(() => {
    let active = true
    setError(null)
    const timer = setTimeout(() => {
      api
        .accessLog({ from, to, username, ip, source, event, limit: PAGE, offset })
        .then((d) => active && setData(d))
        .catch((e) => active && setError(e instanceof Error ? e.message : String(e)))
    }, 250)
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [from, to, username, ip, source, event, offset])

  const input =
    "rounded-md border border-border bg-background px-2 py-1 text-sm focus:outline-none focus:ring-1 focus:ring-primary"

  return (
    <div className="space-y-4" data-testid="access-log-panel">
      <SectionCard
        icon={ShieldCheck}
        title="Registro de accesos"
        description="Quién hizo qué y desde qué IP: logins, acciones del panel y uso de los servicios interactivos (ComfyUI, A1111…). Sin el contenido de las peticiones; se borra solo pasado el plazo de retención."
      >
        <div className="mb-3 flex flex-wrap gap-2">
          <input
            className={input}
            placeholder="Usuario"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            aria-label="Filtrar por usuario"
          />
          <input
            className={input}
            placeholder="IP (o el principio)"
            value={ip}
            onChange={(e) => setIp(e.target.value)}
            aria-label="Filtrar por IP"
          />
          <select
            className={input}
            value={source}
            onChange={(e) => setSource(e.target.value)}
            aria-label="Origen"
          >
            <option value="">Panel y servicios</option>
            <option value="panel">Solo panel</option>
            <option value="gateway">Solo servicios</option>
            <option value="oidc">Solo OIDC</option>
          </select>
          <select
            className={input}
            value={event}
            onChange={(e) => setEvent(e.target.value)}
            aria-label="Tipo"
          >
            <option value="">Todo</option>
            {Object.entries(EVENTS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </div>

        {error && <p className="text-sm text-destructive">{error}</p>}
        {!data && !error && <div className="h-40 animate-pulse rounded-lg bg-muted" />}
        {data && data.items.length === 0 && (
          <p className="text-sm text-muted-foreground">Nada en este periodo con esos filtros.</p>
        )}
        {data && data.items.length > 0 && (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="text-left text-xs text-muted-foreground">
                  <tr>
                    <th className="py-1 pr-3">Cuándo</th>
                    <th className="py-1 pr-3">Usuario</th>
                    <th className="py-1 pr-3">IP</th>
                    <th className="py-1 pr-3">Dónde</th>
                    <th className="py-1 pr-3">Qué</th>
                    <th className="py-1 pr-3">Ruta</th>
                    <th className="py-1 text-right">Resultado</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((row) => (
                    <tr key={row.id} className="border-t border-border/50 align-top">
                      <td className="whitespace-nowrap py-1 pr-3 tabular-nums">
                        {new Date(row.at).toLocaleString("es-ES", {
                          day: "2-digit",
                          month: "2-digit",
                          hour: "2-digit",
                          minute: "2-digit",
                          second: "2-digit",
                        })}
                      </td>
                      <td className="py-1 pr-3">{row.username ?? <span className="text-muted-foreground">anónimo</span>}</td>
                      <td className="whitespace-nowrap py-1 pr-3 font-mono text-xs">{row.clientIp ?? "—"}</td>
                      <td className="py-1 pr-3">
                        {row.source === "gateway" ? SERVICES[row.service ?? ""] ?? row.service ?? "Servicios" : "Panel"}
                      </td>
                      <td className={`py-1 pr-3 ${eventClass(row.event, row.status)}`}>
                        {EVENTS[row.event] ?? row.event}
                      </td>
                      <td className="max-w-[28rem] truncate py-1 pr-3 font-mono text-xs" title={row.userAgent ?? undefined}>
                        {row.method ? `${row.method} ` : ""}
                        {row.path ?? ""}
                      </td>
                      <td className="py-1 text-right tabular-nums">{row.status ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs text-muted-foreground">
              <span>
                {offset + 1}–{offset + data.items.length} de {data.total.toLocaleString("es-ES")}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  className="rounded border border-border px-2 py-1 disabled:opacity-40"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE))}
                >
                  Más recientes
                </button>
                <button
                  type="button"
                  className="rounded border border-border px-2 py-1 disabled:opacity-40"
                  disabled={offset + PAGE >= data.total}
                  onClick={() => setOffset(offset + PAGE)}
                >
                  Más antiguos
                </button>
              </div>
            </div>
          </>
        )}
      </SectionCard>
    </div>
  )
}
