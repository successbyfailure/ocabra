import { useEffect, useState } from "react"
import { Cpu, FlaskConical, Mic } from "lucide-react"
import { api } from "@/api/client"
import { SectionCard } from "@/components/common/SectionCard"
import type { WakewordDevice, WakewordJob } from "@/types/wakeword"
import { LiveTest } from "./devices/LiveTest"
import { VoiceTestPanel } from "./VoiceTestPanel"

type Mode = "browser" | "device"

/**
 * Probar una palabra terminada: grabando con el navegador (un clip y su
 * puntuación) o en directo con un dispositivo remoto, como la oirá ESPHome.
 */
export function TestCard({
  job,
  cutoff,
  onAddPositive,
  onAddAmbient,
  onOpenDevices,
}: {
  job: WakewordJob
  cutoff: number | null
  onAddPositive: (blob: Blob, filename: string) => Promise<void>
  onAddAmbient: (blob: Blob, filename: string) => Promise<void>
  /** Ir a «Dispositivos remotos» para instalar uno. */
  onOpenDevices?: () => void
}) {
  const [mode, setMode] = useState<Mode>("browser")
  const [devices, setDevices] = useState<WakewordDevice[] | null>(null)
  const [deviceId, setDeviceId] = useState("")

  useEffect(() => {
    if (mode !== "device") return
    let alive = true
    const load = () =>
      api.training.wakeword.devices
        .list()
        .then((list) => {
          if (!alive) return
          setDevices(list)
          setDeviceId((id) => id || list.find((d) => d.online)?.id || list[0]?.id || "")
        })
        .catch(() => alive && setDevices([]))
    void load()
    const timer = window.setInterval(() => void load(), 5000)
    return () => {
      alive = false
      window.clearInterval(timer)
    }
  }, [mode])

  const device = devices?.find((d) => d.id === deviceId) ?? null
  const tab = (id: Mode, label: string, Icon: typeof Mic) => (
    <button
      type="button"
      onClick={() => setMode(id)}
      aria-pressed={mode === id}
      className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm ${mode === id ? "border-primary bg-primary/10 font-medium" : "border-border hover:bg-muted"}`}
    >
      <Icon size={14} /> {label}
    </button>
  )

  return (
    <div id={`ww-voice-test-${job.id}`}>
      <SectionCard
        icon={FlaskConical}
        tone="amber"
        title="Probar"
        description="Comprueba si se activa al decirla y si se activa sin decirla."
        actions={
          <div className="flex gap-1.5" role="group" aria-label="Con qué probar">
            {tab("browser", "Con tu voz aquí", Mic)}
            {tab("device", "Con un dispositivo remoto", Cpu)}
          </div>
        }
      >
        {mode === "browser" ? (
          <VoiceTestPanel jobId={job.id} cutoff={cutoff} onAddPositive={onAddPositive} onAddAmbient={onAddAmbient} />
        ) : devices === null ? (
          <p className="text-sm text-muted-foreground">Buscando tus dispositivos…</p>
        ) : devices.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            No tienes ningún dispositivo remoto.{" "}
            {onOpenDevices ? (
              <button type="button" onClick={onOpenDevices} className="text-primary underline-offset-2 hover:underline">
                Instala uno en «Dispositivos remotos»
              </button>
            ) : (
              "Instala uno en «Dispositivos remotos»"
            )}{" "}
            y prueba la palabra con el micrófono que la va a escuchar.
          </p>
        ) : (
          <div className="space-y-3" data-testid="ww-test-device">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor={`ww-test-dev-${job.id}`}>Dispositivo</label>
              <select id={`ww-test-dev-${job.id}`} className="rounded-md border border-border bg-background px-3 py-1.5 text-sm" value={deviceId} onChange={(e) => setDeviceId(e.target.value)}>
                {devices.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.online ? "conectado" : "desconectado"}
                  </option>
                ))}
              </select>
            </div>
            {device && (device.online ? <LiveTest key={device.id} device={device} jobs={[job]} /> : <p className="text-sm text-amber-200">«{device.name}» no está conectado: enciéndelo y espera unos segundos.</p>)}
          </div>
        )}
      </SectionCard>
    </div>
  )
}
