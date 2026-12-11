// Biblioteca de música de espera de Realtime (/ocabra/realtime/music).
import { httpFetch, raiseForStatus, request } from "@/api/http"

export interface RealtimeMusicTrack {
  name: string
  seconds: number
  bytes: number
}

export interface RealtimeMusicLibrary {
  tracks: RealtimeMusicTrack[]
  maxBytes: number
  extensions: string[]
}

const BASE = "/ocabra/realtime/music"
const enc = encodeURIComponent

function normalize(raw: unknown): RealtimeMusicLibrary {
  const r = (raw ?? {}) as Record<string, unknown>
  const tracks = Array.isArray(r.tracks) ? r.tracks : []
  return {
    tracks: tracks.map((t) => {
      const x = (t ?? {}) as Record<string, unknown>
      return { name: String(x.name ?? ""), seconds: Number(x.seconds ?? 0), bytes: Number(x.bytes ?? 0) }
    }),
    maxBytes: Number(r.max_bytes ?? 20 * 1024 * 1024),
    extensions: Array.isArray(r.extensions) ? r.extensions.map(String) : [],
  }
}

export const realtimeMusicApi = {
  list: () => request<unknown>("GET", BASE).then(normalize),
  /** WAV de la pista (ya convertida) para escucharla en el panel. */
  audio: async (name: string): Promise<Blob> => {
    const res = await httpFetch(`${BASE}/${enc(name)}/audio`)
    if (!res.ok) await raiseForStatus(res)
    return res.blob()
  },
  upload: async (file: File, name?: string): Promise<RealtimeMusicLibrary> => {
    const form = new FormData()
    form.append("file", file)
    if (name) form.append("name", name)
    const res = await httpFetch(BASE, { method: "POST", body: form })
    if (!res.ok) await raiseForStatus(res)
    return normalize(await res.json())
  },
  rename: (name: string, newName: string) =>
    request<unknown>("PATCH", `${BASE}/${enc(name)}`, { name: newName }).then(normalize),
  remove: (name: string) => request<unknown>("DELETE", `${BASE}/${enc(name)}`).then(normalize),
}
