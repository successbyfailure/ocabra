import { createElement, useEffect, useState } from "react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { JobList } from "@/components/playground/JobList"
import { PickImage, type PickedImage } from "@/components/playground/PickImage"
import { cn } from "@/lib/cn"
import { isPending, useJobResult, useMediaJobs, type MediaJob } from "@/lib/mediaJobs"

/**
 * Imagen → modelo 3D con el servicio TRELLIS.2, como trabajo en el servidor
 * (``/ocabra/jobs/3d``): sigue aunque se recargue o se cierre la pestaña y el
 * GLB queda en el historial 24 h. El visor es ``<model-viewer>`` y se carga
 * solo al abrir esta pestaña.
 */
export function Model3DInterface({ active = true }: { active?: boolean }) {
  const [image, setImage] = useState<PickedImage | null>(null)
  const [seed, setSeed] = useState("1234")
  // Por debajo de los de Microsoft (500k/2048): la exportación de la malla va
  // por CPU, y con 500k caras llegó a 25+ min (03/12); con 200k, 8,5 min.
  // Se pueden subir en Opciones.
  const [faces, setFaces] = useState(150_000)
  const [texture, setTexture] = useState(1024)
  const [remesh, setRemesh] = useState(1)
  const [sending, setSending] = useState(false)
  const [viewerReady, setViewerReady] = useState(false)
  const [phase, setPhase] = useState<string | null>(null)
  const [shownId, setShownId] = useState<string | null>(null)
  const { jobs, submit, remove } = useMediaJobs("3d", active)
  const running = jobs.some(isPending)

  useEffect(() => {
    if (!active || viewerReady) return
    void import("@google/model-viewer").then(() => setViewerReady(true))
  }, [active, viewerReady])

  // Fase que publica TRELLIS.2 (el endpoint la deja en el estado del servicio).
  useEffect(() => {
    if (!running || !active) return
    const poll = () =>
      api.services
        .list()
        .then((list) => setPhase(list.find((sv) => sv.serviceId === "trellis2")?.detail ?? null))
        .catch(() => {})
    void poll()
    const t = window.setInterval(poll, 3000)
    return () => {
      window.clearInterval(t)
      setPhase(null)
    }
  }, [running, active])

  const shown: MediaJob | null =
    jobs.find((j) => j.id === shownId && j.status === "completed") ?? jobs.find((j) => j.status === "completed") ?? null
  const shownUrl = useJobResult(shown)

  const run = async () => {
    if (!image) return toast.error("Elige una imagen")
    setSending(true)
    try {
      const form = new FormData()
      form.append("image", image.file)
      form.append("seed", seed || "1234")
      form.append("decimation_target", String(faces))
      form.append("texture_size", String(texture))
      form.append("remesh_band", String(remesh))
      await submit(form, { label: `${Math.round(faces / 1000)}k caras · ${texture} px` })
      setShownId(null)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo encolar")
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="h-full rounded-lg border border-border bg-card p-4" data-testid="model3d">
      <div className="grid h-full gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="min-h-0 space-y-3 overflow-y-auto">
          <PickImage label="Foto del objeto" value={image} onChange={setImage} hint="Mejor centrado y sobre fondo liso; el fondo se quita solo" active={active} />
          <details className="text-sm">
            <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Opciones</summary>
            <div className="mt-2 space-y-2">
              <label className="flex items-center justify-between gap-2 text-muted-foreground">
                Seed
                <input value={seed} onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))} className="w-28 rounded-md border border-border bg-background px-2 py-1 text-foreground" />
              </label>
              <label className="block text-muted-foreground">
                Caras: {(faces / 1000).toFixed(0)}k
                <input type="range" min={100_000} max={1_000_000} step={50_000} value={faces} onChange={(e) => setFaces(Number(e.target.value))} className="w-full" />
              </label>
              <label className="block text-muted-foreground">
                Textura: {texture} px
                <input type="range" min={1024} max={4096} step={1024} value={texture} onChange={(e) => setTexture(Number(e.target.value))} className="w-full" />
              </label>
              <label className="block text-muted-foreground" title="Súbelo si el modelo sale con huecos (pierde detalle fino)">
                Cerrar huecos: {remesh}
                <input type="range" min={1} max={4} step={0.5} value={remesh} onChange={(e) => setRemesh(Number(e.target.value))} className="w-full" />
              </label>
            </div>
          </details>
          <button type="button" onClick={() => void run()} disabled={sending || !image} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
            {sending ? "Encolando…" : "Generar 3D"}
          </button>
          <p className="text-xs text-muted-foreground">
            Se genera en el servidor: puedes cambiar de página, recargar o cerrar, y el modelo queda aquí 24 h. Más caras = exportación (por CPU) más larga.
          </p>
          <JobList
            jobs={jobs}
            onRemove={(job) => void remove(job)}
            fileName={(job) => `modelo-${job.id.slice(0, 8)}.glb`}
            extraPending={(job) =>
              job.status === "in_progress" ? <p className="text-xs text-muted-foreground" data-testid="model3d-phase">{phase ?? "Arrancando TRELLIS.2…"}</p> : null
            }
            render={(job) => (
              <button
                type="button"
                onClick={() => setShownId(job.id)}
                className={cn("w-full rounded border px-2 py-1 text-left text-xs", shown?.id === job.id ? "border-primary text-primary" : "border-border hover:bg-muted")}
              >
                {shown?.id === job.id ? "En el visor" : "Ver en el visor"} · {((job.bytes ?? 0) / 1048576).toFixed(1)} MB
              </button>
            )}
            empty="Aún no hay modelos."
          />
        </div>
        <div className="flex min-h-[20rem] flex-col gap-2">
          {shownUrl && viewerReady ? (
            <>
              <div className="min-h-0 flex-1 overflow-hidden rounded-md border border-border bg-background">
                {createElement("model-viewer", {
                  src: shownUrl,
                  "camera-controls": true,
                  "auto-rotate": true,
                  "shadow-intensity": "1",
                  exposure: "1",
                  style: { width: "100%", height: "100%", minHeight: "20rem" },
                })}
              </div>
              <p className="text-xs text-muted-foreground">Arrastra para girar, rueda para acercar.</p>
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center rounded-md border border-dashed border-border p-4 text-center text-sm text-muted-foreground">
              {running ? (phase ?? "Generando el modelo…") : "El modelo 3D sale aquí, para girarlo y descargarlo."}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
