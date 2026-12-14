import { useState } from "react"
import { useLocation, useNavigate } from "react-router"
import { Loader2, LogOut, Menu, Search, X } from "lucide-react"
import * as Tooltip from "@radix-ui/react-tooltip"
import { useAuthStore } from "@/stores/authStore"
import { useServerStatus } from "@/hooks/useServerStatus"
import { api } from "@/api/client"
import { DownloadsIndicator } from "./DownloadsIndicator"
import { FederationStatusChip } from "./FederationStatusChip"

interface HeaderProps {
  sidebarOpen: boolean
  onToggleSidebar: () => void
  connected: boolean
}

const PAGE_TITLES: Record<string, string> = {
  "/dashboard": "Dashboard",
  "/models": "Models",
  "/routers": "Routers",
  "/engines": "Engines",
  "/models/get": "Get models",
  "/playground": "Playground",
  "/stats": "Stats",
  "/logs": "Logs",
  "/api-keys": "API Keys",
  "/settings": "Settings",
  "/users": "Usuarios",
  "/groups": "Grupos",
  "/federation": "Federación",
}

export function Header({ sidebarOpen, onToggleSidebar, connected }: HeaderProps) {
  const [searchQuery, setSearchQuery] = useState("")
  const location = useLocation()
  const navigate = useNavigate()
  const user = useAuthStore((s) => s.user)
  const logout = useAuthStore((s) => s.logout)

  const pageTitle = PAGE_TITLES[location.pathname] ?? ""
  const serverStatus = useServerStatus(4000)
  const activeLoads = serverStatus?.loads.active ?? 0
  const queueDepth = serverStatus?.loads.queue_depth ?? 0
  const inFlight = serverStatus?.workers.in_flight_requests ?? 0
  const loadedCount = serverStatus?.workers.loaded_count ?? 0
  const serviceGpuWaits = serverStatus?.loads.waiting_for_service_gpu ?? []

  async function handleLogout() {
    let endSessionUrl: string | null = null
    try {
      endSessionUrl = (await api.auth.logout()).endSessionUrl
    } catch {
      // session may already be gone
    }
    logout()
    if (endSessionUrl) {
      // Sesión abierta con el SSO: ciérrala también allí (vuelve a /login).
      window.location.assign(endSessionUrl)
      return
    }
    navigate("/login", { replace: true })
  }

  return (
    <header className="mb-4 flex h-10 items-center justify-between gap-4">
      {/* Left: mobile toggle + page title */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onToggleSidebar}
          className="inline-flex items-center gap-2 rounded-md border border-border px-2 py-1.5 text-sm text-muted-foreground hover:bg-muted lg:hidden"
          aria-label="Toggle sidebar"
        >
          {sidebarOpen ? <X size={16} /> : <Menu size={16} />}
        </button>
        <h1 className="text-lg font-semibold text-foreground hidden sm:block">{pageTitle}</h1>
      </div>

      {/* Center: search field (desktop only) */}
      <div className="hidden md:flex flex-1 max-w-md mx-4">
        <div className="relative w-full">
          <Search size={14} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
          <input
            type="text"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape") {
                setSearchQuery("")
                event.currentTarget.blur()
              }
            }}
            placeholder="Buscar modelos, logs..."
            className="w-full rounded-md border border-border bg-background pl-9 pr-3 py-1.5 text-sm text-foreground placeholder:text-muted-foreground/60 focus:outline-none focus:ring-2 focus:ring-primary/50"
          />
        </div>
      </div>

      {/* Right: server-load pill + connection status + user */}
      <div className="flex items-center gap-3">
        <FederationStatusChip />
        <DownloadsIndicator />
        {serverStatus && (activeLoads > 0 || queueDepth > 0 || serviceGpuWaits.length > 0) && (
          <Tooltip.Provider delayDuration={100}>
            <Tooltip.Root>
              <Tooltip.Trigger asChild>
                <span
                  role="status"
                  aria-live="polite"
                  className="hidden sm:inline-flex items-center gap-1.5 rounded-full bg-sky-500/15 px-2.5 py-0.5 text-xs font-medium text-sky-300 cursor-help"
                >
                  <Loader2 size={11} className="animate-spin" />
                  {activeLoads > 0
                    ? `${activeLoads} cargando`
                    : serviceGpuWaits.length > 0
                      ? `${serviceGpuWaits.length} esperando GPU`
                      : `${queueDepth} en cola`}
                </span>
              </Tooltip.Trigger>
              <Tooltip.Portal>
                <Tooltip.Content
                  side="bottom"
                  sideOffset={6}
                  className="z-50 max-w-xs rounded-md border border-border bg-popover px-3 py-2 text-xs shadow-md"
                >
                  <p className="mb-1 font-semibold text-foreground">Cargas activas</p>
                  {serverStatus.loads.in_progress.length > 0 ? (
                    <ul className="mb-2 space-y-0.5 font-mono text-[11px] text-muted-foreground">
                      {serverStatus.loads.in_progress.map((m) => (
                        <li key={m}>· {m}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mb-2 text-muted-foreground">Ninguna en curso</p>
                  )}
                  {serviceGpuWaits.length > 0 && (
                    <>
                      <p className="mb-1 font-semibold text-foreground">Esperando GPU reservada</p>
                      <ul className="mb-2 space-y-0.5 font-mono text-[11px] text-muted-foreground">
                        {serviceGpuWaits.map((w) => (
                          <li key={w.modelId}>
                            · {w.modelId} (por {w.blockedBy})
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                  <p className="text-muted-foreground">
                    En cola: <span className="font-mono">{queueDepth}</span> ·
                    {" "}Cargados: <span className="font-mono">{loadedCount}</span> ·
                    {" "}Requests activas: <span className="font-mono">{inFlight}</span>
                  </p>
                  <Tooltip.Arrow className="fill-border" />
                </Tooltip.Content>
              </Tooltip.Portal>
            </Tooltip.Root>
          </Tooltip.Provider>
        )}
        <span
          role="status"
          aria-live="polite"
          className={`hidden sm:inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
            connected
              ? "bg-emerald-500/15 text-emerald-300"
              : "bg-amber-500/15 text-amber-300"
          }`}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${connected ? "bg-emerald-400" : "bg-amber-400 animate-pulse"}`} />
          {connected ? "Live" : "Reconectando"}
        </span>

        {user && (
          <div className="hidden lg:flex items-center gap-2">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/20 text-xs font-semibold text-primary uppercase">
              {user.username.charAt(0)}
            </div>
            <span className="text-sm text-muted-foreground">{user.username}</span>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="rounded-md p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
              title="Cerrar sesion"
            >
              <LogOut size={14} />
            </button>
          </div>
        )}
      </div>
    </header>
  )
}
