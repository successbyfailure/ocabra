import { useEffect, useRef, useState } from "react"
import { Circle, Loader2, Square, WifiOff } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordDevice } from "@/types/wakeword"
import { LevelMeter, useDeviceLive } from "./useDeviceLive"

export { levelPercent } from "./useDeviceLive"

/** Toma de la palabra: margen antes y después para que no se corte. */
export const TAKE_MS = 2500
/** El ambiente se graba en tramos de un minuto (cada uno se sube al acabar). */
export const AMBIENT_CHUNK_MS = 60_000
/** Destellos de la placa (y números en pantalla) antes de una toma. */
export const COUNTDOWN = 3

/**
 * Graba con el micrófono de una placa en vez del navegador. Mientras está
 * en pantalla enciende el medidor de nivel de la placa. Cada toma (o tramo
 * de ambiente) llega como WAV a ``onRecorded``, igual que la del navegador.
 */
export function DeviceRecorder({
  device,
  mode,
  disabled,
  onRecorded,
}: {
  device: WakewordDevice
  mode: "take" | "long"
  disabled?: boolean
  onRecorded: (blob: Blob, filename: string) => Promise<void> | void
}) {
  const state = useDeviceLive(device)
  const [countdown, setCountdown] = useState<number | null>(null)
  const [capturing, setCapturing] = useState(false)
  const [minutes, setMinutes] = useState(5)
  const [chunk, setChunk] = useState<{ done: number; total: number } | null>(null)
  const stop = useRef(false)

  // El botón de la placa graba una toma (solo las pulsaciones de ahora en adelante).
  const seenButton = useRef<number | null>(device.buttonAt)
  useEffect(() => {
    if (mode !== "take" || state.buttonAt == null || state.buttonAt === seenButton.current) return
    seenButton.current = state.buttonAt
    if (!disabled && !capturing) void recordTake()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.buttonAt])

  const capture = async (ms: number, name: string) => {
    const blob = await api.training.wakeword.devices.capture(device.id, ms)
    await onRecorded(blob, name)
  }

  const recordTake = async () => {
    try {
      // La placa da sus destellos a la vez que la cuenta atrás de la pantalla
      // y empieza a grabar cuando acaban (``countdown`` en la orden).
      setCapturing(true)
      const blob = api.training.wakeword.devices.capture(device.id, TAKE_MS, COUNTDOWN)
      for (let n = COUNTDOWN; n > 0; n--) {
        setCountdown(n)
        await new Promise((r) => setTimeout(r, 700))
      }
      setCountdown(0)
      await onRecorded(await blob, `placa-${Date.now()}.wav`)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "La placa no pudo grabar")
    } finally {
      setCountdown(null)
      setCapturing(false)
    }
  }

  const recordAmbient = async () => {
    stop.current = false
    const total = Math.max(1, Math.round((minutes * 60_000) / AMBIENT_CHUNK_MS))
    setCapturing(true)
    try {
      for (let i = 0; i < total && !stop.current; i++) {
        setChunk({ done: i, total })
        await capture(AMBIENT_CHUNK_MS, `placa-ambiente-${Date.now()}.wav`)
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "La placa no pudo grabar")
    } finally {
      setChunk(null)
      setCapturing(false)
    }
  }

  if (!state.online) {
    return (
      <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 p-3 text-sm text-amber-200" data-testid="ww-device-offline">
        <WifiOff size={16} className="mt-0.5 shrink-0" />
        <span>
          «{state.name}» no está conectada.
          {state.lastSeenAt ? ` Se vio por última vez el ${new Date(state.lastSeenAt).toLocaleString()}.` : " Aún no se ha conectado nunca."} Enchúfala y
          espera unos segundos; si cambiaste de WiFi, reinstálala.
        </span>
      </div>
    )
  }

  return (
    <div className="space-y-3 rounded-md border border-border p-3" data-testid="ww-device-recorder">
      <LevelMeter dbfs={state.levelDbfs} label={`Micrófono de «${state.name}»`} />

      {mode === "take" ? (
        <div className="text-center">
          {countdown != null ? (
            <p className="text-2xl font-semibold" aria-live="assertive">{countdown > 0 ? countdown : "¡Ahora!"}</p>
          ) : (
            <button
              type="button"
              disabled={disabled || capturing}
              onClick={() => void recordTake()}
              className="inline-flex items-center gap-2 rounded-full bg-red-600 px-5 py-2 text-sm font-medium text-white disabled:opacity-50"
            >
              <Circle size={14} className="fill-current" /> Grabar en la placa
            </button>
          )}
          <p className="mt-1 text-xs text-muted-foreground">
            Tras la cuenta atrás (la placa parpadea tres veces), di la palabra hacia ella. Graba {TAKE_MS / 1000} s. Si la placa tiene botón,
            también puedes pulsarlo.
          </p>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-center gap-2">
          {capturing ? (
            <>
              <span className="inline-flex items-center gap-1.5 text-sm"><Loader2 size={14} className="animate-spin" /> Grabando ambiente{chunk ? `: minuto ${chunk.done + 1} de ${chunk.total}` : ""}</span>
              <button type="button" onClick={() => (stop.current = true)} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs">
                <Square size={11} /> Parar tras este minuto
              </button>
            </>
          ) : (
            <>
              <select aria-label="Minutos de ambiente" className="rounded-md border border-border bg-background px-2 py-1 text-sm" value={minutes} onChange={(e) => setMinutes(Number(e.target.value))}>
                {[1, 5, 15, 30, 60].map((m) => (
                  <option key={m} value={m}>{m} min</option>
                ))}
              </select>
              <button type="button" disabled={disabled} onClick={() => void recordAmbient()} className="inline-flex items-center gap-2 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
                <Circle size={12} className="fill-current" /> Grabar ambiente con la placa
              </button>
            </>
          )}
          <p className="w-full text-center text-xs text-muted-foreground">
            Deja la placa donde va a estar y haz vida normal: tele, conversación, cocina. Cada minuto se sube al terminar.
          </p>
        </div>
      )}
    </div>
  )
}
