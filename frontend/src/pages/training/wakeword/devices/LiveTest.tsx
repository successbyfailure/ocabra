import { useEffect, useRef, useState } from "react"
import { Play, Square, Zap } from "lucide-react"
import { api } from "@/api/client"
import type { WakewordDevice, WakewordJob } from "@/types/wakeword"

/** Segundos de escucha por sesión (el máximo que graba la placa de una vez). */
export const LISTEN_SECONDS = 120
/** Lo que enseña la gráfica. */
const WINDOW_S = 20

export interface LivePoint {
  t: number
  p: number
}

/** Puntos de la gráfica (x 0–100 en los últimos ``WINDOW_S`` s, y 0–100). */
export function chartPath(points: LivePoint[], now: number): string {
  const visible = points.filter((pt) => pt.t >= now - WINDOW_S)
  return visible
    .map((pt, i) => {
      const x = ((pt.t - (now - WINDOW_S)) / WINDOW_S) * 100
      const y = 100 - Math.max(0, Math.min(1, pt.p)) * 100
      return `${i === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`
    })
    .join(" ")
}

/**
 * La placa escucha y oCabra pasa su audio por la palabra entrenada, como
 * haría ESPHome: puntuación en directo frente al umbral y cada activación con
 * su hora. Sirve para ver si salta al decirla y si salta sin decirla.
 */
export function LiveTest({ device, jobs }: { device: WakewordDevice; jobs: WakewordJob[] }) {
  const ready = jobs.filter((j) => j.status === "completed")
  const [jobId, setJobId] = useState(ready[0]?.id ?? "")
  const [running, setRunning] = useState(false)
  const [points, setPoints] = useState<LivePoint[]>([])
  const [hits, setHits] = useState<{ t: number; p: number; at: Date }[]>([])
  const [cutoff, setCutoff] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const source = useRef<EventSource | null>(null)

  useEffect(() => () => source.current?.close(), [])
  useEffect(() => {
    if (!jobId && ready[0]) setJobId(ready[0].id)
  }, [ready, jobId])

  const stop = () => {
    source.current?.close()
    source.current = null
    setRunning(false)
  }

  const start = () => {
    if (!jobId) return
    setError(null)
    setPoints([])
    setHits([])
    const es = new EventSource(api.training.wakeword.devices.listenUrl(device.id, jobId, LISTEN_SECONDS), { withCredentials: true })
    source.current = es
    setRunning(true)
    es.addEventListener("start", (e) => setCutoff(JSON.parse((e as MessageEvent).data).cutoff))
    es.addEventListener("score", (e) => {
      const pt = JSON.parse((e as MessageEvent).data) as LivePoint
      setPoints((prev) => [...prev.filter((x) => x.t >= pt.t - WINDOW_S), pt])
    })
    es.addEventListener("detection", (e) => {
      const pt = JSON.parse((e as MessageEvent).data) as LivePoint
      setHits((prev) => [{ ...pt, at: new Date() }, ...prev].slice(0, 50))
    })
    es.addEventListener("end", () => stop())
    es.addEventListener("error", (e) => {
      const data = (e as MessageEvent).data
      if (data) setError(JSON.parse(data).detail ?? "Error")
      else if (es.readyState === EventSource.CLOSED) setError("Se cortó la conexión con oCabra")
      stop()
    })
  }

  if (ready.length === 0) {
    return <p className="text-sm text-muted-foreground">Cuando termines de entrenar una palabra, aquí podrás probarla en directo con esta placa.</p>
  }

  const now = points.length ? points[points.length - 1].t : 0
  const last = points.length ? points[points.length - 1].p : 0
  const cut = cutoff ?? 0.9
  return (
    <div className="space-y-3" data-testid="ww-live-test">
      <div className="flex flex-wrap items-end gap-2">
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-live-job">Palabra</label>
          <select id="ww-live-job" className="rounded-md border border-border bg-background px-3 py-1.5 text-sm" value={jobId} disabled={running} onChange={(e) => setJobId(e.target.value)}>
            {ready.map((j) => (
              <option key={j.id} value={j.id}>
                «{j.wakeWord}»{j.name && j.name !== j.wakeWord ? ` · ${j.name}` : ""}
              </option>
            ))}
          </select>
        </div>
        {running ? (
          <button type="button" onClick={stop} className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted">
            <Square size={13} /> Parar
          </button>
        ) : (
          <button type="button" disabled={!device.online} onClick={start} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
            <Play size={13} /> Escuchar {LISTEN_SECONDS / 60} min
          </button>
        )}
        <span className="ml-auto inline-flex items-center gap-1.5 rounded-full border border-border px-3 py-1 text-sm">
          <Zap size={13} className={hits.length ? "text-amber-300" : "text-muted-foreground"} /> {hits.length} activación{hits.length === 1 ? "" : "es"}
        </span>
      </div>

      <div className="relative h-32 overflow-hidden rounded-md border border-border bg-muted/30">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" aria-label="Puntuación de la palabra en directo">
          <line x1="0" x2="100" y1={100 - cut * 100} y2={100 - cut * 100} stroke="currentColor" strokeDasharray="2 2" className="text-amber-400" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
          <path d={chartPath(points, now)} fill="none" stroke="currentColor" className="text-sky-400" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
        </svg>
        <span className="absolute right-2 top-1 text-[11px] text-amber-300">umbral {cut.toFixed(2)}</span>
        <span className="absolute bottom-1 left-2 text-[11px] text-muted-foreground">
          {running ? `Escuchando · ahora ${last.toFixed(2)}` : points.length ? "Parado" : "Pulsa Escuchar y di la palabra hacia la placa"}
        </span>
      </div>

      {error && <p className="rounded-md border border-red-500/30 bg-red-500/10 p-2 text-xs text-red-200" role="alert">{error}</p>}

      {hits.length > 0 && (
        <ul className="max-h-40 space-y-1 overflow-y-auto text-sm" aria-label="Activaciones">
          {hits.map((h) => (
            <li key={`${h.t}`} className="flex justify-between rounded-md bg-amber-500/10 px-2 py-1">
              <span className="inline-flex items-center gap-1.5"><Zap size={12} className="text-amber-300" /> {h.at.toLocaleTimeString()}</span>
              <span className="tabular-nums text-muted-foreground">puntuación {h.p.toFixed(3)}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="text-xs text-muted-foreground">
        Di la palabra unas cuantas veces (cerca, lejos, bajito) y después habla normal o pon la tele: lo que salte sin decirla son falsas activaciones.
      </p>
    </div>
  )
}
