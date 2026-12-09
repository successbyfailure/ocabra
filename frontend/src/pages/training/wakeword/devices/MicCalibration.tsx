import { useState } from "react"
import { CheckCircle2, Copy, Loader2, Mic, Ruler, VolumeX } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordDevice, WakewordDeviceGain, WakewordGainAdvice, WakewordLevels } from "@/types/wakeword"
import { LevelMeter, useDeviceLive } from "./useDeviceLive"

/** Pasos del ES7210 (y la mayoría de conversores): de 3 en 3 dB hasta 36, más 37,5. */
export const ADC_STEPS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 37.5]
export const FACTOR_STEPS = [1, 2, 4, 8, 16, 32]

type StepId = "noise" | "near" | "far"

const STEPS: { id: StepId; title: string; how: string; ms: number; icon: typeof Mic; speak: boolean }[] = [
  { id: "noise", title: "Silencio de la sala", how: "No hables: 5 segundos de la habitación tal cual.", ms: 5000, icon: VolumeX, speak: false },
  { id: "near", title: "La palabra a 1 metro", how: "Tras la cuenta atrás, di la palabra con voz normal a un metro de la placa.", ms: 2500, icon: Mic, speak: true },
  { id: "far", title: "La palabra a 3 metros", how: "Ahora desde donde la dirías normalmente, unos 3 metros, con voz normal.", ms: 2500, icon: Ruler, speak: true },
]

/** Fragmento para el YAML de ESPHome con la ganancia elegida. */
export function esphomeGainYaml(gain: WakewordDeviceGain | null): string {
  if (!gain) return ""
  const lines: string[] = []
  if (gain.db != null) {
    lines.push("audio_adc:", "  - platform: es7210", "    # …lo que ya tengas…", `    mic_gain: ${gain.db}dB`)
  }
  if (gain.factor > 1) {
    lines.push("micro_wake_word:", "  microphone:", "    microphone: <tu micrófono>", `    gain_factor: ${gain.factor}`)
  }
  return lines.join("\n")
}

/** «-32 dBFS» o «—». */
function db(value: number | null | undefined): string {
  return value == null ? "—" : `${value.toFixed(0)} dBFS`
}

/**
 * Calibrar el micrófono de una placa: tres medidas cortas (silencio, la
 * palabra de cerca y de lejos), un consejo de ganancia y el control para
 * aplicarla en directo. La ganancia elegida es la que hay que poner luego
 * en el YAML del dispositivo: las muestras deben sonar como sonará él.
 */
export function MicCalibration({ device }: { device: WakewordDevice }) {
  const live = useDeviceLive(device)
  const gain = live.gain
  const [measures, setMeasures] = useState<Partial<Record<StepId, WakewordLevels>>>({})
  const [running, setRunning] = useState<StepId | null>(null)
  const [countdown, setCountdown] = useState<number | null>(null)
  const [advice, setAdvice] = useState<WakewordGainAdvice | null>(null)
  const [applying, setApplying] = useState(false)

  const measure = async (step: (typeof STEPS)[number]) => {
    setRunning(step.id)
    setAdvice(null)
    try {
      if (step.speak) {
        for (const n of [3, 2, 1]) {
          setCountdown(n)
          await new Promise((r) => setTimeout(r, 700))
        }
        setCountdown(0)
      }
      const levels = await api.training.wakeword.devices.measure(device.id, step.ms)
      const next = { ...measures, [step.id]: levels }
      setMeasures(next)
      if (next.far) {
        setAdvice(await api.training.wakeword.devices.advice(device.id, { noise: next.noise ?? null, near: next.near ?? null, far: next.far }))
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo medir")
    } finally {
      setRunning(null)
      setCountdown(null)
    }
  }

  const apply = async (data: { db?: number; factor?: number }) => {
    setApplying(true)
    try {
      await api.training.wakeword.devices.setGain(device.id, data)
      // Con otra ganancia las medidas ya no valen: se repiten.
      setMeasures({})
      setAdvice(null)
      toast.success("Ganancia aplicada: vuelve a medir para comprobarla")
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "La placa no aceptó la ganancia")
    } finally {
      setApplying(false)
    }
  }

  if (!live.online) {
    return <p className="text-sm text-muted-foreground">Conecta la placa para calibrar su micrófono.</p>
  }
  if (!gain) {
    return (
      <p className="text-sm text-muted-foreground">
        Esta placa lleva un firmware anterior a la 0.2 y no permite cambiar la ganancia: reinstálala para tener la última versión.
      </p>
    )
  }

  const yaml = esphomeGainYaml(gain)
  return (
    <div className="space-y-4" data-testid="ww-mic-calibration">
      <LevelMeter dbfs={live.levelDbfs} label="Nivel en directo" />

      <div className="flex flex-wrap items-end gap-3">
        {gain.db != null && (
          <div>
            <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-gain-db">Ganancia analógica</label>
            <select id="ww-gain-db" className="rounded-md border border-border bg-background px-3 py-1.5 text-sm" value={String(gain.db)} disabled={applying} onChange={(e) => void apply({ db: Number(e.target.value) })}>
              {ADC_STEPS.filter((v) => v <= (gain.dbMax ?? 37.5)).map((v) => (
                <option key={v} value={String(v)}>{v} dB{v === 24 ? " (de fábrica)" : ""}</option>
              ))}
            </select>
          </div>
        )}
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-gain-factor">Ganancia digital</label>
          <select id="ww-gain-factor" className="rounded-md border border-border bg-background px-3 py-1.5 text-sm" value={String(gain.factor)} disabled={applying} onChange={(e) => void apply({ factor: Number(e.target.value) })}>
            {FACTOR_STEPS.map((v) => (
              <option key={v} value={String(v)}>×{v}{v === 1 ? " (sin amplificar)" : ""}</option>
            ))}
          </select>
        </div>
        {applying && <Loader2 size={16} className="mb-2 animate-spin text-muted-foreground" />}
        <p className="basis-full text-xs text-muted-foreground">
          {gain.db != null
            ? "Sube primero la analógica: mejora la voz frente al ruido del propio conversor. La digital solo si la analógica ya está al máximo."
            : "Esta placa no tiene ganancia analógica: la digital sube la voz y el ruido por igual."}
        </p>
      </div>

      <ol className="grid gap-2 md:grid-cols-3">
        {STEPS.map((step, i) => {
          const m = measures[step.id]
          const Icon = step.icon
          return (
            <li key={step.id} className={`space-y-2 rounded-lg border p-3 ${m ? "border-emerald-500/40" : "border-border"}`}>
              <p className="flex items-center gap-2 font-medium">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-muted text-xs">{i + 1}</span>
                <Icon size={14} className="text-muted-foreground" /> {step.title}
              </p>
              <p className="text-xs text-muted-foreground">{step.how}</p>
              {running === step.id ? (
                <p className="text-sm font-semibold" aria-live="assertive">
                  {countdown != null && countdown > 0 ? countdown : step.speak ? "¡Ahora!" : "Midiendo…"}
                </p>
              ) : (
                <button type="button" disabled={running != null} onClick={() => void measure(step)} className="rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50">
                  {m ? "Repetir" : "Medir"}
                </button>
              )}
              {m && (
                <dl className="grid grid-cols-2 gap-x-2 text-xs">
                  {step.speak ? (
                    <>
                      <dt className="text-muted-foreground">Voz</dt>
                      <dd className="tabular-nums">{db(m.loudestDbfs)}</dd>
                      <dt className="text-muted-foreground">Pico</dt>
                      <dd className={`tabular-nums ${m.clipping > 0 ? "text-red-300" : ""}`}>{db(m.peakDbfs)}{m.clipping > 0 ? " · satura" : ""}</dd>
                    </>
                  ) : (
                    <>
                      <dt className="text-muted-foreground">Ruido de fondo</dt>
                      <dd className="tabular-nums">{db(m.loudestDbfs)}</dd>
                    </>
                  )}
                </dl>
              )}
            </li>
          )
        })}
      </ol>

      {advice && (
        <div className={`rounded-lg border p-3 text-sm ${advice.status === "ok" ? "border-emerald-500/40 bg-emerald-500/10" : "border-amber-500/40 bg-amber-500/10"}`} role="status" data-testid="ww-gain-advice">
          <p className="flex items-start gap-2">
            {advice.status === "ok" ? <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-300" /> : <Ruler size={16} className="mt-0.5 shrink-0 text-amber-300" />}
            <span>
              {advice.message}
              {advice.snrDb != null && <span className="text-muted-foreground"> (voz {advice.snrDb.toFixed(0)} dB por encima del ruido)</span>}
            </span>
          </p>
          {(advice.suggestDb != null || advice.suggestFactor != null) && (
            <button
              type="button"
              disabled={applying}
              onClick={() => void apply(advice.suggestDb != null ? { db: advice.suggestDb } : { factor: advice.suggestFactor ?? 1 })}
              className="mt-2 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
            >
              Aplicar {advice.suggestDb != null ? `${advice.suggestDb} dB` : `×${advice.suggestFactor}`}
            </button>
          )}
        </div>
      )}

      {yaml && (
        <div className="space-y-1">
          <p className="text-xs text-muted-foreground">
            Pon esta misma ganancia en el YAML de ESPHome del dispositivo: las muestras que grabes ahora deben sonar como sonará él.
          </p>
          <div className="relative">
            <pre className="overflow-x-auto rounded-md bg-muted/50 p-2 text-xs">{yaml}</pre>
            <button type="button" onClick={() => void navigator.clipboard.writeText(yaml).then(() => toast.success("Copiado"))} className="absolute right-1 top-1 rounded p-1 text-muted-foreground hover:bg-muted" aria-label="Copiar el YAML">
              <Copy size={12} />
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
