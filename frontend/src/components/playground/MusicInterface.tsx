import { useState } from "react"
import { Shuffle } from "lucide-react"
import { toast } from "sonner"
import { JobList } from "@/components/playground/JobList"
import { useMediaJobs } from "@/lib/mediaJobs"

const field = "w-full rounded-md border border-border bg-background px-3 py-2 text-sm"

/** Generar música con ACE-Step (``/v1/audio/generate``). */
export function MusicInterface({ modelId, active = true }: { modelId: string; active?: boolean }) {
  const [prompt, setPrompt] = useState("")
  const [lyrics, setLyrics] = useState("")
  const [duration, setDuration] = useState(30)
  const [bpm, setBpm] = useState("")
  const [language, setLanguage] = useState("es")
  const [seed, setSeed] = useState("")
  const [format, setFormat] = useState("mp3")
  const [sending, setSending] = useState(false)
  // En el servidor: sigue aunque se recargue o se cierre la pestaña.
  const { jobs, submit, remove } = useMediaJobs("music", active)

  const run = async () => {
    if (!modelId) return toast.error("Elige un modelo")
    if (!prompt.trim()) return toast.error("Describe la música")
    setSending(true)
    try {
      await submit(
        JSON.stringify({
          model: modelId,
          prompt: prompt.trim(),
          ...(lyrics.trim() ? { lyrics: lyrics.trim(), vocal_language: language } : {}),
          audio_duration: duration,
          ...(Number(bpm) > 0 ? { bpm: Number(bpm) } : {}),
          seed: seed ? Number(seed) : -1,
          response_format: format,
        }),
        // Para el historial, sin el prompt (no se guarda).
        { json: true, model: modelId, label: `${duration} s · ${format}${lyrics.trim() ? " · con letra" : " · instrumental"}` },
      )
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo encolar")
    } finally {
      setSending(false)
    }
  }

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
            <button type="button" onClick={() => void run()} disabled={sending || !modelId} className="ml-auto rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              {sending ? "Encolando…" : "Generar música"}
            </button>
          </div>
        </div>
        <div className="min-w-0">
          <JobList
            jobs={jobs}
            onRemove={(job) => void remove(job)}
            fileName={(job) => `musica-${job.id.slice(0, 8)}.${job.mime?.includes("wav") ? "wav" : job.mime?.includes("flac") ? "flac" : "mp3"}`}
            render={(_job, url) => <audio src={url} controls className="w-full" />}
            empty="Las pistas salen aquí y se quedan 24 h: puedes cambiar de página, recargar o cerrar mientras se componen."
          />
        </div>
      </div>
    </div>
  )
}
