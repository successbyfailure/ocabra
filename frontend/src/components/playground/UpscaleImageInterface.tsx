import { useState } from "react"
import { toast } from "sonner"
import { JobList } from "@/components/playground/JobList"
import { PickImage, type PickedImage } from "@/components/playground/PickImage"
import { useMediaJobs } from "@/lib/mediaJobs"

/** Antes / después con una cortinilla (solo mientras el original sigue en memoria). */
function Compare({ original, result }: { original: string; result: string }) {
  const [split, setSplit] = useState(50)
  return (
    <div className="space-y-1">
      <div className="relative overflow-hidden rounded-md border border-border" data-testid="upscale-compare">
        <img src={result} alt="Escalada" className="block w-full" />
        <div className="absolute inset-y-0 left-0 overflow-hidden" style={{ width: `${split}%` }}>
          <img src={original} alt="Original" className="block h-full max-w-none object-cover" style={{ width: `${10000 / Math.max(split, 1)}%` }} />
        </div>
        <div className="absolute inset-y-0 w-0.5 bg-white/70" style={{ left: `${split}%` }} />
        <span className="absolute left-2 top-2 rounded bg-black/60 px-1.5 text-[11px]">original</span>
        <span className="absolute right-2 top-2 rounded bg-black/60 px-1.5 text-[11px]">escalada</span>
      </div>
      <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))} className="w-full" aria-label="Comparar" />
    </div>
  )
}

/** Escalar una foto con un modelo upscaler, como trabajo en el servidor. */
export function UpscaleImageInterface({ modelId, active = true }: { modelId: string; active?: boolean }) {
  const [image, setImage] = useState<PickedImage | null>(null)
  const [scale, setScale] = useState("")
  const [format, setFormat] = useState("png")
  const [sending, setSending] = useState(false)
  // Original de cada trabajo lanzado en esta pestaña (para comparar).
  const [originals, setOriginals] = useState<Record<string, string>>({})
  const { jobs, submit, remove } = useMediaJobs("upscale_image", active)

  const run = async () => {
    if (!modelId) return toast.error("Elige un modelo")
    if (!image) return toast.error("Elige una imagen")
    setSending(true)
    try {
      const form = new FormData()
      form.append("image", image.file)
      form.append("model", modelId)
      form.append("output_format", format)
      if (scale) form.append("scale", scale)
      const job = await submit(form, { model: modelId, label: `${scale ? `×${scale}` : "factor del modelo"} · ${format}` })
      setOriginals((o) => ({ ...o, [job.id]: image.url }))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo encolar")
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="upscale-image">
      <div className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-3">
          <PickImage label="Imagen a escalar" value={image} onChange={setImage} active={active} />
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <label className="flex items-center gap-1.5 text-muted-foreground">
              Factor
              <select value={scale} onChange={(e) => setScale(e.target.value)} className="rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
                <option value="">el del modelo</option>
                <option value="2">×2</option>
                <option value="3">×3</option>
                <option value="4">×4</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-muted-foreground">
              Formato
              <select value={format} onChange={(e) => setFormat(e.target.value)} className="rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
                <option value="png">PNG</option>
                <option value="webp">WebP</option>
                <option value="jpeg">JPEG</option>
              </select>
            </label>
          </div>
          <button type="button" onClick={() => void run()} disabled={sending || !image || !modelId} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
            {sending ? "Encolando…" : "Escalar"}
          </button>
        </div>
        <div className="min-w-0">
          <JobList
            jobs={jobs}
            onRemove={(job) => void remove(job)}
            fileName={(job) => `escalada-${job.id.slice(0, 8)}.${job.mime?.split("/")[1] ?? "png"}`}
            render={(job, url) =>
              originals[job.id] ? <Compare original={originals[job.id]} result={url} /> : <img src={url} alt="Escalada" className="w-full rounded-md border border-border" />
            }
            empty="El resultado sale aquí (24 h), con una cortinilla para comparar con el original."
          />
        </div>
      </div>
    </div>
  )
}
