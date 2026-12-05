import { useRef, useState } from "react"
import { Upload } from "lucide-react"
import { toast } from "sonner"
import { JobList } from "@/components/playground/JobList"
import { useMediaJobs, type MediaJob } from "@/lib/mediaJobs"

const statsOf = (job: MediaJob) => {
  const m = job.meta ?? {}
  return [
    m["x-ocabra-input-resolution"] && `${m["x-ocabra-input-resolution"]} → ${m["x-ocabra-delivered-height"] ? `${m["x-ocabra-delivered-height"]}p` : m["x-ocabra-model-resolution"] ?? "?"}`,
    m["x-ocabra-frames"] && `${m["x-ocabra-frames"]} fotogramas`,
    m["x-ocabra-vram-peak-mb"] && `pico ${Math.round(Number(m["x-ocabra-vram-peak-mb"]) / 1024)} GB VRAM`,
  ]
    .filter(Boolean)
    .join(" · ")
}

/** Escalar/restaurar un vídeo corto, como trabajo en el servidor. */
export function UpscaleVideoInterface({ modelId, active = true }: { modelId: string; active?: boolean }) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [height, setHeight] = useState("")
  const [sending, setSending] = useState(false)
  const { jobs, submit, remove } = useMediaJobs("upscale_video", active)

  const pick = (f: File | undefined) => {
    if (!f) return
    if (!f.type.startsWith("video/")) return toast.error("Eso no es un vídeo")
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }

  const run = async () => {
    if (!modelId || !file) return
    setSending(true)
    try {
      const form = new FormData()
      form.append("file", file)
      form.append("model", modelId)
      if (height) form.append("target_height", height)
      await submit(form, { model: modelId, label: `${(file.size / 1048576).toFixed(0)} MB · ${height ? `${height}p` : "altura del modelo"}` })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo encolar")
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="upscale-video">
      <p className="text-xs text-muted-foreground">
        Para clips cortos: el vídeo sube entero (máx. 512 MB) y vuelve sin audio. Se procesa en el servidor: puedes cambiar de página o cerrar, y queda aquí 24 h.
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
            <button type="button" onClick={() => void run()} disabled={sending || !file || !modelId} className="ml-auto rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
              {sending ? "Subiendo…" : "Escalar vídeo"}
            </button>
          </div>
        </div>
        <div className="min-w-0">
          <JobList
            jobs={jobs}
            onRemove={(job) => void remove(job)}
            fileName={(job) => `escalado-${job.id.slice(0, 8)}.mp4`}
            render={(job, url) => (
              <div className="space-y-1">
                <video src={url} controls className="w-full rounded-md border border-border" />
                {statsOf(job) && <p className="text-xs text-muted-foreground">{statsOf(job)}</p>}
              </div>
            )}
            empty="El vídeo escalado sale aquí."
          />
        </div>
      </div>
    </div>
  )
}
