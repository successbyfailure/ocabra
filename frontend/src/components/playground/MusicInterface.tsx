import { useEffect, useState } from "react"
import { Download, Shuffle } from "lucide-react"
import { toast } from "sonner"
import { playgroundFetch } from "@/lib/playgroundNode"
import { download, errorOf } from "@/components/playground/PickImage"

interface Track {
  id: string
  url: string
  prompt: string
  seconds: number
  took: number
  format: string
}

const field = "w-full rounded-md border border-border bg-background px-3 py-2 text-sm"

/** Generar música con ACE-Step (``/v1/audio/generate``). */
export function MusicInterface({ modelId }: { modelId: string }) {
  const [prompt, setPrompt] = useState("")
  const [lyrics, setLyrics] = useState("")
  const [duration, setDuration] = useState(30)
  const [bpm, setBpm] = useState("")
  const [language, setLanguage] = useState("es")
  const [seed, setSeed] = useState("")
  const [format, setFormat] = useState("mp3")
  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [tracks, setTracks] = useState<Track[]>([])

  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [running])

  const run = async () => {
    if (!modelId) return toast.error("Elige un modelo")
    if (!prompt.trim()) return toast.error("Describe la música")
    setRunning(true)
    setStartedAt(Date.now())
    const started = performance.now()
    try {
      const response = await playgroundFetch("/v1/audio/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelId,
          prompt: prompt.trim(),
          ...(lyrics.trim() ? { lyrics: lyrics.trim(), vocal_language: language } : {}),
          audio_duration: duration,
          ...(Number(bpm) > 0 ? { bpm: Number(bpm) } : {}),
          seed: seed ? Number(seed) : -1,
          response_format: format,
        }),
      })
      if (!response.ok) throw new Error(await errorOf(response))
      const url = URL.createObjectURL(await response.blob())
      setTracks((t) => [
        { id: `${Date.now()}`, url, prompt: prompt.trim(), seconds: duration, took: (performance.now() - started) / 1000, format },
        ...t,
      ])
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo generar")
    } finally {
      setRunning(false)
      setStartedAt(null)
    }
  }

  const elapsed = startedAt ? Math.floor((now - startedAt) / 1000) : 0
  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="music">
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3">
          <label className="block space-y-1 text-sm">
            <span className="text-muted-foreground">Estilo</span>
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={3} className={field} placeholder="rock indie con guitarras limpias, batería suave, voz femenina, melancólico" />
          </label>
          <label className="block space-y-1 text-sm">
            <span className="text-muted-foreground">Letra (opcional; vacía = instrumental)</span>
            <textarea value={lyrics} onChange={(e) => setLyrics(e.target.value)} rows={6} className={field} placeholder={"[verse]\n…\n[chorus]\n…"} />
          </label>
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <label className="flex items-center gap-2 text-muted-foreground">
              Duración {duration} s
              <input type="range" min={10} max={240} step={5} value={duration} onChange={(e) => setDuration(Number(e.target.value))} />
            </label>
            <label className="flex items-center gap-1.5 text-muted-foreground">
              BPM
              <input value={bpm} onChange={(e) => setBpm(e.target.value.replace(/\D/g, ""))} placeholder="auto" className="w-16 rounded-md border border-border bg-background px-2 py-1 text-foreground" />
            </label>
            {lyrics.trim() && (
              <label className="flex items-center gap-1.5 text-muted-foreground">
                Idioma
                <select value={language} onChange={(e) => setLanguage(e.target.value)} className="rounded-md border border-border bg-background px-2 py-1 text-foreground">
                  <option value="es">Español</option>
                  <option value="en">Inglés</option>
                  <option value="fr">Francés</option>
                  <option value="it">Italiano</option>
                  <option value="pt">Portugués</option>
                  <option value="ja">Japonés</option>
                </select>
              </label>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <label className="flex items-center gap-1.5 text-muted-foreground">
              Seed
              <input value={seed} onChange={(e) => setSeed(e.target.value.replace(/[^\d]/g, ""))} placeholder="aleatoria" className="w-28 rounded-md border border-border bg-background px-2 py-1 text-foreground" />
            </label>
            <button type="button" onClick={() => setSeed(String(Math.floor(Math.random() * 2 ** 31)))} className="rounded-md border border-border p-1.5 hover:bg-muted" title="Seed aleatoria fija">
              <Shuffle size={14} />
            </button>
            <select value={format} onChange={(e) => setFormat(e.target.value)} className="rounded-md border border-border bg-background px-2 py-1.5" aria-label="Formato">
              <option value="mp3">MP3</option>
              <option value="wav">WAV</option>
              <option value="flac">FLAC</option>
            </select>
            <button type="button" onClick={() => void run()} disabled={running || !modelId} className="ml-auto rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              {running ? `Componiendo… ${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}` : "Generar música"}
            </button>
          </div>
        </div>
        <div className="space-y-2">
          {tracks.length === 0 ? (
            <div className="flex h-full min-h-[12rem] items-center justify-center rounded-md border border-dashed border-border text-sm text-muted-foreground">
              {running ? "Componiendo…" : "Las pistas generadas salen aquí."}
            </div>
          ) : (
            tracks.map((t) => (
              <div key={t.id} className="space-y-1 rounded-md border border-border bg-background/60 p-2">
                <p className="truncate text-xs text-muted-foreground" title={t.prompt}>
                  {t.prompt} · {t.seconds} s · en {t.took.toFixed(0)} s
                </p>
                <div className="flex items-center gap-2">
                  <audio src={t.url} controls className="w-full" />
                  <button type="button" onClick={() => download(t.url, `musica-${t.id}.${t.format}`)} className="rounded-md border border-border p-1.5 hover:bg-muted" title="Descargar">
                    <Download size={14} />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  )
}
