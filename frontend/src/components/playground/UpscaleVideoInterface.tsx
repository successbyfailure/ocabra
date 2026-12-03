import { useEffect, useRef, useState } from "react"
import { Download, Upload } from "lucide-react"
import { toast } from "sonner"
import { playgroundFetch } from "@/lib/playgroundNode"
import { download, errorOf } from "@/components/playground/PickImage"

interface Result {
  url: string
  name: string
  stats: string
  seconds: number
}

/** Escalar/restaurar un vídeo corto (``/ocabra/video/upscale``). */
export function UpscaleVideoInterface({ modelId }: { modelId: string }) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [height, setHeight] = useState("")
  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [result, setResult] = useState<Result | null>(null)

  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(t)
  }, [running])

  const pick = (f: File | undefined) => {
    if (!f) return
    if (!f.type.startsWith("video/")) return toast.error("Eso no es un vídeo")
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
  }

  const run = async () => {
    if (!modelId || !file) return
    setRunning(true)
    setStartedAt(Date.now())
    const started = performance.now()
    try {
      const form = new FormData()
      form.append("file", file)
      form.append("model", modelId)
      if (height) form.append("target_height", height)
      const response = await playgroundFetch("/ocabra/video/upscale", { method: "POST", body: form })
      if (!response.ok) throw new Error(await errorOf(response))
      const h = (k: string) => response.headers.get(`x-ocabra-${k}`)
      const stats = [
        h("input-resolution") && `${h("input-resolution")} → ${h("delivered-height") ? `${h("delivered-height")}p` : h("model-resolution")}`,
        h("frames") && `${h("frames")} fotogramas`,
        h("fps") && `${h("fps")} fps`,
        h("vram-peak-mb") && `pico ${Math.round(Number(h("vram-peak-mb")) / 1024)} GB VRAM`,
      ]
        .filter(Boolean)
        .join(" · ")
      setResult({
        url: URL.createObjectURL(await response.blob()),
        name: `${file.name.replace(/\.[^.]+$/, "")}-escalado.mp4`,
        stats,
        seconds: (performance.now() - started) / 1000,
      })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo escalar el vídeo")
    } finally {
      setRunning(false)
      setStartedAt(null)
    }
  }

  const elapsed = startedAt ? Math.floor((now - startedAt) / 1000) : 0
  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="upscale-video">
      <p className="text-xs text-muted-foreground">
        Para clips cortos: el vídeo sube entero (máx. 512 MB) y vuelve sin audio. Tarda varias veces la duración del clip.
      </p>
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-3">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              pick(e.dataTransfer.files?.[0])
            }}
            className="flex w-full flex-col items-center justify-center gap-2 rounded-md border border-dashed border-border bg-background/60 p-3 text-xs text-muted-foreground hover:bg-muted/40"
          >
            {preview ? <video src={preview} controls className="max-h-64 w-full rounded" /> : <Upload size={20} />}
            <span>{file ? `${file.name} · ${(file.size / 1048576).toFixed(1)} MB (clic para cambiar)` : "Clic o arrastra un vídeo"}</span>
          </button>
          <input ref={inputRef} type="file" accept="video/*" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <label className="flex items-center gap-1.5 text-muted-foreground">
              Altura de salida
              <select value={height} onChange={(e) => setHeight(e.target.value)} className="rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
                <option value="">la del modelo</option>
                <option value="720">720p</option>
                <option value="1080">1080p</option>
                <option value="1440">1440p</option>
                <option value="2160">2160p</option>
              </select>
            </label>
            <button type="button" onClick={() => void run()} disabled={running || !file || !modelId} className="ml-auto rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              {running ? `Escalando… ${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}` : "Escalar vídeo"}
            </button>
          </div>
        </div>
        <div>
          {result ? (
            <div className="space-y-2">
              <video src={result.url} controls className="w-full rounded-md border border-border" />
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                <span>
                  {result.stats} · {result.seconds.toFixed(0)} s
                </span>
                <button type="button" onClick={() => download(result.url, result.name)} className="ml-auto inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 hover:bg-muted">
                  <Download size={12} /> Descargar
                </button>
              </div>
            </div>
          ) : (
            <div className="flex h-full min-h-[12rem] items-center justify-center rounded-md border border-dashed border-border text-sm text-muted-foreground">
              {running ? "Escalando…" : "El vídeo escalado sale aquí."}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
