import { createElement, useEffect, useState } from "react"
import { Download } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { playgroundFetch } from "@/lib/playgroundNode"
import { download, errorOf, PickImage, type PickedImage } from "@/components/playground/PickImage"

interface Mesh {
  url: string
  name: string
  seconds: number | null
  mb: number
}

/**
 * Imagen → modelo 3D con el servicio TRELLIS.2 (``/ocabra/3d/generate``).
 * El visor es ``<model-viewer>`` y se carga solo al abrir esta pestaña.
 */
export function Model3DInterface({ active = true }: { active?: boolean }) {
  const [image, setImage] = useState<PickedImage | null>(null)
  const [seed, setSeed] = useState("1234")
  // Por debajo de los de Microsoft (500k/2048): la exportación de la malla va
  // por CPU con la 3090 reservada, y con 500k caras llegó a 25+ min bloqueando
  // a los modelos de chat de los usuarios (03/12); con 200k, 8,5 min. Se pueden subir en Opciones.
  const [faces, setFaces] = useState(150_000)
  const [texture, setTexture] = useState(1024)
  const [remesh, setRemesh] = useState(1)
  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [mesh, setMesh] = useState<Mesh | null>(null)
  const [viewerReady, setViewerReady] = useState(false)
  // Fase que publica TRELLIS.2 (el endpoint la deja en el estado del servicio).
  const [phase, setPhase] = useState<string | null>(null)

  useEffect(() => {
    if (!active || viewerReady) return
    void import("@google/model-viewer").then(() => setViewerReady(true))
  }, [active, viewerReady])

  useEffect(() => {
    if (!running) return
    const t = window.setInterval(() => setNow(Date.now()), 1000)
    const poll = window.setInterval(() => {
      api.services
        .list()
        .then((list) => setPhase(list.find((sv) => sv.serviceId === "trellis2")?.detail ?? null))
        .catch(() => {})
    }, 3000)
    return () => {
      window.clearInterval(t)
      window.clearInterval(poll)
      setPhase(null)
    }
  }, [running])

  const run = async () => {
    if (!image) return toast.error("Elige una imagen")
    setRunning(true)
    setStartedAt(Date.now())
    try {
      const form = new FormData()
      form.append("image", image.file)
      form.append("seed", seed || "1234")
      form.append("decimation_target", String(faces))
      form.append("texture_size", String(texture))
      form.append("remesh_band", String(remesh))
      const response = await playgroundFetch("/ocabra/3d/generate", { method: "POST", body: form })
      if (!response.ok) throw new Error(await errorOf(response))
      const blob = await response.blob()
      setMesh({
        url: URL.createObjectURL(blob),
        name: `${image.file.name.replace(/\.[^.]+$/, "")}.glb`,
        seconds: Number(response.headers.get("x-ocabra-seconds")) || null,
        mb: blob.size / 1048576,
      })
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo generar el modelo")
    } finally {
      setRunning(false)
      setStartedAt(null)
    }
  }

  const elapsed = startedAt ? Math.floor((now - startedAt) / 1000) : 0
  return (
    <div className="h-full space-y-4 rounded-lg border border-border bg-card p-4" data-testid="model3d">
      <div className="grid h-full gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-3">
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
          <button type="button" onClick={() => void run()} disabled={running || !image} className="w-full rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
            {running ? `Generando… ${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, "0")}` : "Generar 3D"}
          </button>
          <p className="text-xs text-muted-foreground">
            Usa el servicio TRELLIS.2 en la GPU grande, que queda ocupada hasta que termina (más caras = exportación más larga). Si estaba parado, arrancarlo tarda unos minutos.
          </p>
        </div>
        <div className="flex min-h-[20rem] flex-col gap-2">
          {mesh && viewerReady ? (
            <>
              <div className="min-h-0 flex-1 overflow-hidden rounded-md border border-border bg-background">
                {createElement("model-viewer", {
                  src: mesh.url,
                  "camera-controls": true,
                  "auto-rotate": true,
                  "shadow-intensity": "1",
                  exposure: "1",
                  style: { width: "100%", height: "100%", minHeight: "20rem" },
                })}
              </div>
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span>
                  {mesh.mb.toFixed(1)} MB{mesh.seconds ? ` · generado en ${mesh.seconds.toFixed(0)} s` : ""} · arrastra para girar, rueda para acercar
                </span>
                <button type="button" onClick={() => download(mesh.url, mesh.name)} className="ml-auto inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 hover:bg-muted">
                  <Download size={12} /> GLB
                </button>
              </div>
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center rounded-md border border-dashed border-border text-sm text-muted-foreground">
              {running ? (
                <div className="max-w-md space-y-1 text-center" data-testid="model3d-phase">
                  <p>Generando el modelo… {Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</p>
                  <p className="text-xs">{phase ?? "Arrancando TRELLIS.2 (si estaba parado tarda unos minutos)…"}</p>
                </div>
              ) : (
                "El modelo 3D sale aquí, para girarlo y descargarlo."
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
