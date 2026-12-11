import { useEffect, useRef, useState } from "react"
import { Music, Pause, Pencil, Play, Trash2, Upload } from "lucide-react"
import { toast } from "sonner"
import { SectionCard, StatusChip } from "@/components/common/SectionCard"
import { realtimeMusicApi, type RealtimeMusicTrack } from "@/api/realtimeMusic"
import { useAuthStore } from "@/stores/authStore"

function duration(seconds: number): string {
  const s = Math.round(seconds)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`
}

/**
 * Ajustes → General: pistas propias para la música de espera de Realtime
 * (``thinking_sound`` = «Pista: …» o «Mezcla aleatoria»). Se convierten al
 * subirlas (mono, volumen igualado al de la música sintética).
 */
export function RealtimeMusicLibrary({ onChange }: { onChange?: (names: string[]) => void }) {
  const isAdmin = useAuthStore((s) => s.hasRole("system_admin"))
  const [tracks, setTracks] = useState<RealtimeMusicTrack[]>([])
  const [maxMb, setMaxMb] = useState(20)
  const [extensions, setExtensions] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [playing, setPlaying] = useState<string | null>(null)
  const [editing, setEditing] = useState<string | null>(null)
  const [newName, setNewName] = useState("")
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const urlRef = useRef<string | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)

  const apply = (lib: { tracks: RealtimeMusicTrack[]; maxBytes: number; extensions: string[] }) => {
    setTracks(lib.tracks)
    setMaxMb(Math.round(lib.maxBytes / (1024 * 1024)))
    setExtensions(lib.extensions)
    onChange?.(lib.tracks.map((t) => t.name))
  }

  useEffect(() => {
    realtimeMusicApi.list().then(apply).catch(() => undefined)
    return () => {
      audioRef.current?.pause()
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const stop = () => {
    audioRef.current?.pause()
    setPlaying(null)
  }

  const play = async (name: string) => {
    if (playing === name) return stop()
    try {
      const blob = await realtimeMusicApi.audio(name)
      if (urlRef.current) URL.revokeObjectURL(urlRef.current)
      urlRef.current = URL.createObjectURL(blob)
      audioRef.current?.pause()
      const audio = new Audio(urlRef.current)
      audio.onended = () => setPlaying(null)
      audioRef.current = audio
      await audio.play()
      setPlaying(name)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se ha podido reproducir")
    }
  }

  const upload = async (file: File) => {
    setBusy(true)
    try {
      apply(await realtimeMusicApi.upload(file))
      toast.success(`«${file.name}» añadida`)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se ha podido subir")
    } finally {
      setBusy(false)
      if (fileRef.current) fileRef.current.value = ""
    }
  }

  const rename = async (name: string) => {
    const target = newName.trim()
    if (!target || target === name) return setEditing(null)
    try {
      apply(await realtimeMusicApi.rename(name, target))
      setEditing(null)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se ha podido renombrar")
    }
  }

  const remove = async (name: string) => {
    if (!window.confirm(`¿Borrar la pista «${name}»? Si alguien la usa, sonará la música sintética.`)) return
    try {
      if (playing === name) stop()
      apply(await realtimeMusicApi.remove(name))
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se ha podido borrar")
    }
  }

  return (
    <SectionCard
      icon={Music}
      tone="violet"
      title="Música de espera (Realtime)"
      description="Pistas propias para sonar mientras el asistente piensa. Se eligen en «Fondo entre frases» (una pista en bucle, o «Mezcla aleatoria»: una distinta en cada espera, sin repetir hasta agotarlas). Al subirlas se convierten a mono con el mismo volumen que la música sintética."
      actions={<StatusChip tone={tracks.length ? "ok" : "idle"}>{tracks.length} pistas</StatusChip>}
      testId="realtime-music-library"
    >
      {tracks.length === 0 ? (
        <p className="text-sm text-muted-foreground">Todavía no hay pistas.</p>
      ) : (
        <ul className="divide-y divide-border/60 rounded-md border border-border/60">
          {tracks.map((t) => (
            <li key={t.name} className="flex items-center gap-2 px-3 py-2 text-sm">
              <button
                type="button"
                onClick={() => void play(t.name)}
                aria-label={playing === t.name ? `Parar ${t.name}` : `Escuchar ${t.name}`}
                className="rounded p-1.5 hover:bg-muted"
              >
                {playing === t.name ? <Pause size={14} /> : <Play size={14} />}
              </button>
              {editing === t.name ? (
                <input
                  autoFocus
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void rename(t.name)
                    if (e.key === "Escape") setEditing(null)
                  }}
                  onBlur={() => void rename(t.name)}
                  aria-label={`Nuevo nombre de ${t.name}`}
                  className="flex-1 rounded border border-border bg-background px-2 py-1 text-sm"
                />
              ) : (
                <span className="flex-1 truncate">{t.name}</span>
              )}
              <span className="text-xs text-muted-foreground">{duration(t.seconds)}</span>
              {isAdmin && (
                <>
                  <button
                    type="button"
                    onClick={() => {
                      setEditing(t.name)
                      setNewName(t.name)
                    }}
                    aria-label={`Renombrar ${t.name}`}
                    className="rounded p-1.5 hover:bg-muted"
                  >
                    <Pencil size={14} />
                  </button>
                  <button
                    type="button"
                    onClick={() => void remove(t.name)}
                    aria-label={`Borrar ${t.name}`}
                    className="rounded p-1.5 text-destructive hover:bg-destructive/10"
                  >
                    <Trash2 size={14} />
                  </button>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      {isAdmin && (
        <div className="flex flex-wrap items-center gap-3">
          <input
            ref={fileRef}
            type="file"
            accept={extensions.join(",") || "audio/*"}
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) void upload(file)
            }}
          />
          <button
            type="button"
            disabled={busy}
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-md border border-border px-3 py-2 text-sm hover:bg-muted disabled:opacity-50"
          >
            <Upload size={14} />
            {busy ? "Convirtiendo…" : "Subir pista"}
          </button>
          <span className="text-xs text-muted-foreground">
            {extensions.join(", ")} · hasta {maxMb} MB
          </span>
        </div>
      )}
    </SectionCard>
  )
}
