import { useCallback, useEffect, useRef, useState } from "react"
import { playgroundFetch } from "@/lib/playgroundNode"

export type MediaJobKind = "music" | "3d" | "upscale_image" | "upscale_video"

/** Endpoint directo de cada tipo: lo que se usa en un nodo «sin datos». */
const DIRECT_PATH: Record<MediaJobKind, string> = {
  music: "/v1/audio/generate",
  "3d": "/ocabra/3d/generate",
  upscale_image: "/v1/images/upscale",
  upscale_video: "/ocabra/video/upscale",
}

export interface MediaJob {
  id: string
  kind: MediaJobKind
  model: string | null
  status: "queued" | "in_progress" | "completed" | "failed" | "cancelled"
  label: string | null
  error: string | null
  mime: string | null
  bytes: number | null
  meta: Record<string, string | number>
  queuePosition: number | null
  createdAt: string | null
  startedAt: string | null
  completedAt: string | null
  expiresAt: string | null
  /** Resultado ya en el navegador (llamada directa en un nodo «sin datos»). */
  localUrl?: string
}

export const isPending = (j: MediaJob) => j.status === "queued" || j.status === "in_progress"

async function errorText(response: Response): Promise<string> {
  const body = await response.json().catch(() => ({}))
  const detail = body?.error?.message ?? body?.detail?.error?.message ?? body?.detail ?? `HTTP ${response.status}`
  return typeof detail === "string" ? detail : JSON.stringify(detail)
}

/**
 * Trabajos largos del Playground (``/ocabra/jobs``): se encolan en el
 * servidor, siguen aunque se recargue o se cierre el navegador, y el
 * resultado queda en el historial 24 h. En un nodo «sin datos» (403) no se
 * guarda nada: se llama al endpoint directamente, como antes.
 */
export function useMediaJobs(kind: MediaJobKind, active = true) {
  const [jobs, setJobs] = useState<MediaJob[]>([])
  const [loaded, setLoaded] = useState(false)
  const localRef = useRef<MediaJob[]>([])

  const refresh = useCallback(async () => {
    try {
      const response = await playgroundFetch(`/ocabra/jobs?kind=${kind}&limit=20`)
      if (!response.ok) return
      const data = (await response.json()) as { jobs: MediaJob[] }
      setJobs([...localRef.current, ...data.jobs])
    } catch {
      // Sin red o sin servidor: se reintenta en la siguiente vuelta.
    } finally {
      setLoaded(true)
    }
  }, [kind])

  const pending = jobs.some(isPending)
  useEffect(() => {
    if (!active) return
    void refresh()
    if (!pending) return
    const t = window.setInterval(() => void refresh(), 3000)
    return () => window.clearInterval(t)
  }, [active, pending, refresh])

  const submit = useCallback(
    async (body: BodyInit, opts: { model?: string; label?: string; json?: boolean } = {}) => {
      const params = new URLSearchParams()
      if (opts.model) params.set("model", opts.model)
      if (opts.label) params.set("label", opts.label)
      const headers = opts.json ? { "Content-Type": "application/json" } : undefined
      const response = await playgroundFetch(`/ocabra/jobs/${kind}?${params}`, { method: "POST", body, headers })
      if (response.status === 403) {
        // Nodo «sin datos»: no hay trabajos; directo, y el resultado solo en esta pestaña.
        const direct = await playgroundFetch(DIRECT_PATH[kind], { method: "POST", body, headers })
        if (!direct.ok) throw new Error(await errorText(direct))
        const blob = await direct.blob()
        const meta: Record<string, string> = {}
        direct.headers.forEach((v, k) => {
          if (k.startsWith("x-ocabra-")) meta[k] = v
        })
        const job: MediaJob = {
          id: `local-${Date.now()}`, kind, model: opts.model ?? null, status: "completed", label: opts.label ?? null,
          error: null, mime: blob.type, bytes: blob.size, meta, queuePosition: null,
          createdAt: new Date().toISOString(), startedAt: null, completedAt: new Date().toISOString(), expiresAt: null,
          localUrl: URL.createObjectURL(blob),
        }
        localRef.current = [job, ...localRef.current]
        setJobs((j) => [job, ...j])
        return job
      }
      if (!response.ok) throw new Error(await errorText(response))
      const job = (await response.json()) as MediaJob
      setJobs((j) => [job, ...j.filter((x) => x.id !== job.id)])
      return job
    },
    [kind],
  )

  const remove = useCallback(async (job: MediaJob) => {
    if (job.localUrl) {
      localRef.current = localRef.current.filter((x) => x.id !== job.id)
    } else {
      await playgroundFetch(`/ocabra/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" })
    }
    setJobs((j) => j.filter((x) => x.id !== job.id))
  }, [])

  return { jobs, loaded, submit, remove, refresh }
}

const urlCache = new Map<string, string>()

/** URL local (blob) del resultado de un trabajo terminado. */
export function useJobResult(job: MediaJob | null): string | null {
  const [url, setUrl] = useState<string | null>(() => (job ? job.localUrl ?? urlCache.get(job.id) ?? null : null))
  useEffect(() => {
    if (!job || job.status !== "completed") return setUrl(null)
    if (job.localUrl) return setUrl(job.localUrl)
    const cached = urlCache.get(job.id)
    if (cached) return setUrl(cached)
    let cancelled = false
    void playgroundFetch(`/ocabra/jobs/${encodeURIComponent(job.id)}/content`).then(async (r) => {
      if (!r.ok || cancelled) return
      const objectUrl = URL.createObjectURL(await r.blob())
      urlCache.set(job.id, objectUrl)
      setUrl(objectUrl)
    })
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, job?.status, job?.localUrl])
  return url
}

/** «3:05» desde una fecha ISO hasta ahora (o hasta ``end``). */
export function since(start: string | null, end: string | null = null, now = Date.now()): string {
  if (!start) return ""
  const s = Math.max(0, Math.floor(((end ? Date.parse(end) : now) - Date.parse(start)) / 1000))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
}
