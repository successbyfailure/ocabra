import { useState } from "react"
import { Download } from "lucide-react"
import { toast } from "sonner"
import { playgroundFetch } from "@/lib/playgroundNode"
import { cn } from "@/lib/cn"
import { download, errorOf, PickImage, type PickedImage } from "@/components/playground/PickImage"

interface Result {
  url: string
  name: string
  inSize: string
  outSize: string
  seconds: number
}

const sizeOf = (url: string) =>
  new Promise<string>((resolve) => {
    const img = new Image()
    img.onload = () => resolve(`${img.naturalWidth}×${img.naturalHeight}`)
    img.onerror = () => resolve("?")
    img.src = url
  })

/** Escalar una foto con un modelo upscaler (``/v1/images/upscale``). */
export function UpscaleImageInterface({ modelId, active = true }: { modelId: string; active?: boolean }) {
  const [image, setImage] = useState<PickedImage | null>(null)
  const [scale, setScale] = useState("")
  const [format, setFormat] = useState("png")
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<Result | null>(null)
  const [split, setSplit] = useState(50)

  const run = async () => {
    if (!modelId) return toast.error("Elige un modelo")
    if (!image) return toast.error("Elige una imagen")
    setRunning(true)
    const started = performance.now()
    try {
      const form = new FormData()
      form.append("image", image.file)
      form.append("model", modelId)
      form.append("output_format", format)
      if (scale) form.append("scale", scale)
      const response = await playgroundFetch("/v1/images/upscale", { method: "POST", body: form })
      if (!response.ok) throw new Error(await errorOf(response))
      const url = URL.createObjectURL(await response.blob())
      setResult({
        url,
        name: `${image.file.name.replace(/\.[^.]+$/, "")}-x${scale || "max"}.${format}`,
        inSize: await sizeOf(image.url),
        outSize: await sizeOf(url),
        seconds: (performance.now() - started) / 1000,
      })
      setSplit(50)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo escalar")
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="upscale-image">
      <div className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-3">
          <PickImage label="Imagen a escalar" value={image} onChange={(v) => { setImage(v); setResult(null) }} active={active} />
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
          <button type="button" onClick={() => void run()} disabled={running || !image || !modelId} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
            {running ? "Escalando…" : "Escalar"}
          </button>
        </div>
        <div className="min-h-[16rem]">
          {result && image ? (
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
                <span>
                  {result.inSize} → <span className="text-foreground">{result.outSize}</span> en {result.seconds.toFixed(1)} s
                </span>
                <button type="button" onClick={() => download(result.url, result.name)} className="ml-auto inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 hover:bg-muted">
                  <Download size={12} /> Descargar
                </button>
              </div>
              {/* Antes / después: el escalado se ve en el detalle, con una cortinilla. */}
              <div className="relative overflow-hidden rounded-md border border-border" data-testid="upscale-compare">
                <img src={result.url} alt="Escalada" className="block w-full" />
                <div className="absolute inset-y-0 left-0 overflow-hidden" style={{ width: `${split}%` }}>
                  <img src={image.url} alt="Original" className="block h-full max-w-none object-cover" style={{ width: `${10000 / Math.max(split, 1)}%` }} />
                </div>
                <div className="absolute inset-y-0 w-0.5 bg-white/70" style={{ left: `${split}%` }} />
                <span className="absolute left-2 top-2 rounded bg-black/60 px-1.5 text-[11px]">original</span>
                <span className="absolute right-2 top-2 rounded bg-black/60 px-1.5 text-[11px]">escalada</span>
              </div>
              <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))} className="w-full" aria-label="Comparar" />
            </div>
          ) : (
            <div className={cn("flex h-full items-center justify-center rounded-md border border-dashed border-border text-sm text-muted-foreground")}>
              {running ? "Escalando…" : "El resultado sale aquí, con una cortinilla para comparar con el original."}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
