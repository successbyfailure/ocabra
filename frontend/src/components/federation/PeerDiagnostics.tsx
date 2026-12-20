import { useCallback, useEffect, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { Loader2, RefreshCw } from "lucide-react"
import { httpFetch, raiseForStatus, request } from "@/api/http"
import { btnCls, errMsg } from "@/components/federation/shared"
import type { FederationPeer } from "@/types"

type Json = Record<string, unknown>

interface Snapshot {
  version: string | null
  status: Json | null
  gpus: Json[]
  backends: Json[]
  errors: Json[]
  /** ``/ocabra/diagnostics/gpu`` (null on nodes older than 0.216). */
  gpuReport: GpuReport | null
  workerLogs: { name: string; sizeBytes: number; modified: number }[]
  failures: string[]
}

interface LlamaBuild {
  backend: string
  installed: boolean
  version: string | null
  installSource: string | null
  ociRef: string | null
  gpuRuntime: string | null
  mesa: string | null
  rocm?: string | null
  hipTargets?: string | null
  listDevices: { ok: boolean; devices: { name: string; description: string }[]; output: string } | null
}

export interface GpuReport {
  vendor: string | null
  amdCards: {
    index: number
    name: string
    pciSlot: string
    gfxTarget: string | null
    hsaOverride?: string | null
    vramTotalMb: number
  }[]
  host: {
    kernel: string | null
    uid: number
    groups: number[]
    renderNodes: { path: string; gid: number | null; accessible: boolean }[]
    kfd: boolean
    kfdAccessible?: boolean
    hsaOverrideEnv?: string | null
    composeFile: string | null
  }
  llamaBuilds: LlamaBuild[]
  problems: string[]
}

const num = (v: unknown) => (typeof v === "number" ? v : Number(v ?? 0))

/**
 * Remote diagnostics of a federation peer (permission «Diagnóstico remoto»
 * on that node): its version and load, GPUs, backends with their install
 * logs, and the latest failed requests. Read through the federation proxy,
 * so it works for tunnelled nodes without a reachable URL.
 */
export function PeerDiagnosticsDialog({
  peer,
  onOpenChange,
}: {
  peer: FederationPeer | null
  onOpenChange: (open: boolean) => void
}) {
  const [snap, setSnap] = useState<Snapshot | null>(null)
  const [loading, setLoading] = useState(false)
  const [logFor, setLogFor] = useState<string | null>(null)
  const [log, setLog] = useState<string[] | null>(null)
  const base = peer ? `/ocabra/federation/peers/${encodeURIComponent(peer.peer_id)}/proxy` : ""

  const load = useCallback(async () => {
    if (!peer) return
    setLoading(true)
    const failures: string[] = []
    const get = async <T,>(path: string, fallback: T): Promise<T> => {
      try {
        return await request<T>("GET", `${base}${path}`)
      } catch (err) {
        failures.push(`${path}: ${errMsg(err)}`)
        return fallback
      }
    }
    const [health, status, gpus, backends, recent, gpuReport, workerLogs] = await Promise.all([
      get<Json | null>("/health", null),
      get<Json | null>("/ocabra/status", null),
      get<Json[]>("/ocabra/gpus", []),
      get<Json[] | Json>("/ocabra/backends", []),
      get<Json | null>("/ocabra/stats/recent?limit=100", null),
      get<GpuReport | null>("/ocabra/diagnostics/gpu", null),
      get<Snapshot["workerLogs"]>("/ocabra/diagnostics/worker-logs", []),
    ])
    const list = Array.isArray(backends) ? backends : ((backends.backends as Json[]) ?? [])
    const requests = ((recent?.requests as Json[]) ?? []).filter((r) => r.error || num(r.statusCode) >= 400)
    setSnap({
      version: (health?.version as string) ?? null,
      status,
      gpus,
      backends: list.filter((b) => b.install_status !== "not_installed"),
      errors: requests.slice(0, 12),
      gpuReport,
      workerLogs,
      failures,
    })
    setLoading(false)
  }, [peer, base])

  useEffect(() => {
    setSnap(null)
    setLogFor(null)
    setLog(null)
    if (peer) void load()
  }, [peer, load])

  const showLog = async (backend: string) => {
    setLogFor(backend)
    setLog(null)
    try {
      const out = await request<Json>("GET", `${base}/ocabra/backends/${encodeURIComponent(backend)}/logs`)
      setLog(((out.lines as string[]) ?? []).slice(-80))
    } catch (err) {
      setLog([errMsg(err)])
    }
  }

  const showWorkerLog = async (name: string) => {
    setLogFor(name)
    setLog(null)
    try {
      const res = await httpFetch(
        `${base}/ocabra/diagnostics/worker-logs/${encodeURIComponent(name)}?max_bytes=65536`,
      )
      if (!res.ok) await raiseForStatus(res)
      setLog((await res.text()).split("\n").slice(-200))
    } catch (err) {
      setLog([errMsg(err)])
    }
  }

  const workers = (snap?.status?.workers as Json) ?? {}
  const loads = (snap?.status?.loads as Json) ?? {}

  return (
    <Dialog.Root open={peer !== null} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-3xl -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <Dialog.Title className="text-lg font-semibold">Diagnóstico de {peer?.name}</Dialog.Title>
              <Dialog.Description className="text-sm text-muted-foreground">
                Estado, GPUs, backends y últimos errores, a través de la federación.
              </Dialog.Description>
            </div>
            <button type="button" className={btnCls} disabled={loading} onClick={() => void load()}>
              {loading ? <Loader2 size={12} className="animate-spin" /> : <RefreshCw size={12} />} Actualizar
            </button>
          </div>

          {!snap ? (
            <div className="mt-6 flex items-center gap-2 text-sm text-muted-foreground">
              <Loader2 size={14} className="animate-spin" /> Consultando…
            </div>
          ) : (
            <div className="mt-4 space-y-4 text-sm" data-testid="peer-diagnostics">
              <section>
                <h3 className="mb-1 font-medium">Estado</h3>
                <p className="text-muted-foreground">
                  v{snap.version ?? "?"} · {num(workers.loaded_count)} modelos cargados ·{" "}
                  {num(workers.in_flight_requests)} peticiones en curso · {num(loads.active)} cargas activas ·{" "}
                  {num(loads.queue_depth)} en cola
                </p>
              </section>

              <section>
                <h3 className="mb-1 font-medium">GPUs</h3>
                {snap.gpus.length === 0 ? (
                  <p className="text-muted-foreground">Sin GPUs (o no se pudieron leer).</p>
                ) : (
                  <ul className="space-y-0.5">
                    {snap.gpus.map((g) => {
                      const total = num(g.total_vram_mb ?? g.totalVramMb)
                      const used = num(g.used_vram_mb ?? g.usedVramMb)
                      return (
                        <li key={String(g.index)} className="text-muted-foreground">
                          GPU {String(g.index)} · {String(g.name)} · {(used / 1024).toFixed(1)}/
                          {(total / 1024).toFixed(1)} GB · {String(g.temperature_c ?? g.temperatureC ?? "?")} °C ·{" "}
                          {String(g.utilization_pct ?? g.utilizationPct ?? "?")} %
                        </li>
                      )
                    })}
                  </ul>
                )}
              </section>

              {snap.gpuReport && <GpuReportSection report={snap.gpuReport} />}

              <section>
                <h3 className="mb-1 font-medium">Backends</h3>
                <ul className="space-y-1">
                  {snap.backends.map((b) => {
                    const type = String(b.backend_type)
                    return (
                      <li key={type} className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs">{type}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-xs ${
                            b.install_status === "error"
                              ? "bg-red-500/15 text-red-300"
                              : b.install_status === "installed"
                                ? "bg-emerald-500/15 text-emerald-300"
                                : "bg-muted text-muted-foreground"
                          }`}
                        >
                          {String(b.install_status)}
                        </span>
                        {b.error ? <span className="text-xs text-red-300">{String(b.error).slice(0, 160)}</span> : null}
                        <button type="button" className={btnCls} onClick={() => void showLog(type)}>
                          Log
                        </button>
                      </li>
                    )
                  })}
                </ul>
                {snap.workerLogs.length > 0 && (
                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    <span className="text-xs text-muted-foreground">Logs de llama.cpp:</span>
                    {snap.workerLogs.slice(0, 12).map((w) => (
                      <button key={w.name} type="button" className={btnCls} onClick={() => void showWorkerLog(w.name)}>
                        {w.name.replace(/^llama-cpp-worker-/, "").replace(/\.log$/, "")}
                      </button>
                    ))}
                  </div>
                )}
                {logFor && (
                  <pre className="mt-2 max-h-64 overflow-auto rounded-md bg-background p-2 text-xs">
                    {log === null ? "…" : log.length ? log.join("\n") : `(${logFor} sin log)`}
                  </pre>
                )}
              </section>

              <section>
                <h3 className="mb-1 font-medium">Últimos errores</h3>
                {snap.errors.length === 0 ? (
                  <p className="text-muted-foreground">Ninguno entre las últimas peticiones.</p>
                ) : (
                  <ul className="space-y-1">
                    {snap.errors.map((r) => (
                      <li key={String(r.id)} className="text-xs">
                        <span className="text-muted-foreground">
                          {new Date(String(r.startedAt)).toLocaleString()} · {String(r.modelId ?? "?")} ·{" "}
                          {String(r.statusCode ?? "")}
                        </span>{" "}
                        <span className="text-red-300">{String(r.error ?? "").slice(0, 200)}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              {snap.failures.length > 0 && (
                <p className="text-xs text-amber-400">
                  No se pudo leer: {snap.failures.join(" · ")}
                </p>
              )}
            </div>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

/** GPU vendor, what the api container can reach and what each llama.cpp build
 *  sees: enough to tell a permissions problem from a wrong build remotely. */
export function GpuReportSection({ report }: { report: GpuReport }) {
  const nodes = report.host.renderNodes
  return (
    <section data-testid="peer-gpu-report">
      <h3 className="mb-1 font-medium">GPU y llama.cpp</h3>
      <p className="text-muted-foreground">
        Fabricante: {report.vendor ?? "ninguno"} · kernel {report.host.kernel ?? "?"} · /dev/dri:{" "}
        {nodes.length === 0
          ? "no montado"
          : nodes.map((n) => `${n.path.replace("/dev/dri/", "")} (gid ${n.gid}${n.accessible ? "" : ", sin permiso"})`).join(", ")}
        {report.vendor === "amd"
          ? ` · /dev/kfd: ${!report.host.kfd ? "no (sin ROCm)" : report.host.kfdAccessible === false ? "sin permiso" : "sí"}`
          : ""}
        {report.host.hsaOverrideEnv ? ` · HSA_OVERRIDE_GFX_VERSION=${report.host.hsaOverrideEnv}` : ""}
        {report.host.composeFile ? ` · ${report.host.composeFile}` : ""}
      </p>
      {report.amdCards.length > 0 && (
        <p className="text-muted-foreground">
          AMD:{" "}
          {report.amdCards
            .map(
              (c) =>
                `${c.name} ${c.gfxTarget ?? ""}${c.hsaOverride ? ` (ROCm como ${c.hsaOverride})` : ""} ${(c.vramTotalMb / 1024).toFixed(1)} GB (${c.pciSlot})`,
            )
            .join(" · ")}
        </p>
      )}
      {report.problems.length > 0 && (
        <ul className="mt-1 space-y-0.5 text-xs text-amber-400">
          {report.problems.map((p) => (
            <li key={p}>⚠ {p}</li>
          ))}
        </ul>
      )}
      <ul className="mt-1 space-y-1">
        {report.llamaBuilds.map((b) => (
          <li key={b.backend} className="text-xs">
            <span className="font-mono">{b.backend}</span>{" "}
            {b.installed ? (
              <>
                <span className="text-muted-foreground">
                  {b.gpuRuntime} · {b.version ?? "?"}
                  {b.mesa ? ` · Mesa ${b.mesa}` : ""}
                  {b.rocm ? ` · ROCm ${b.rocm}` : ""}
                  {b.hipTargets ? ` (${b.hipTargets.split(";").join(" ")})` : ""}
                  {b.ociRef ? ` · ${b.ociRef.split(":").pop()}` : ""}
                </span>
                {" → "}
                {b.listDevices?.devices.length ? (
                  <span className="text-emerald-300">{b.listDevices.devices.map((d) => `${d.name}: ${d.description}`).join(" · ")}</span>
                ) : (
                  <details className="inline">
                    <summary className="inline cursor-pointer text-red-300">no ve GPUs</summary>
                    <pre className="mt-1 max-h-40 overflow-auto rounded bg-background p-2">{b.listDevices?.output ?? ""}</pre>
                  </details>
                )}
              </>
            ) : (
              <span className="text-muted-foreground">no instalado</span>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}
