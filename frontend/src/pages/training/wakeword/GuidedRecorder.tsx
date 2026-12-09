import { useMemo, useState } from "react"
import { AlertTriangle, CheckCircle2, Lightbulb, SkipForward } from "lucide-react"
import type { WakewordDevice, WakewordSampleFile } from "@/types/wakeword"
import { DeviceRecorder } from "./devices/DeviceRecorder"
import { SampleRecorder } from "./SampleRecorder"
import {
  DEVICE_MIN_RMS,
  GUIDED_PROMPTS,
  assessTake,
  countTakes,
  decodeTake,
  guidedFilename,
  nextScriptItem,
  promptFor,
  promptFromFilename,
  scriptProgress,
  type ScriptItem,
  type TakeQuality,
} from "./recordingQuality"

/** Comprueba una toma; si el navegador no puede decodificarla, se da por buena. */
export async function checkTake(blob: Blob, minRms?: number): Promise<TakeQuality | null> {
  const decoded = await decodeTake(blob)
  return decoded ? assessTake(decoded.samples, decoded.sampleRate, minRms) : null
}

/**
 * Grabación guiada: sesión por persona con indicaciones que rotan (distancia,
 * volumen, tono, ruido), control de calidad de cada toma antes de subirla y
 * recuento por persona e indicación.
 */
export function GuidedRecorder({
  speaker,
  files,
  disabled,
  upload,
  check = checkTake,
  device = null,
  script = null,
}: {
  speaker: string
  files: WakewordSampleFile[]
  disabled?: boolean
  /** Grabar con el micrófono de esta placa en vez del navegador. */
  device?: WakewordDevice | null
  /** Guion por bloques (A cerca, B lejos… o las frases parecidas): la siguiente
   *  línea pendiente de cada persona. Sin guion, indicaciones que rotan. */
  script?: ScriptItem[] | null
  upload: (blob: Blob, filename: string) => Promise<void>
  check?: (blob: Blob) => Promise<TakeQuality | null>
}) {
  const [skip, setSkip] = useState(0)
  const [pending, setPending] = useState<{ blob: Blob; filename: string; quality: TakeQuality } | null>(null)
  const [last, setLast] = useState<TakeQuality | null>(null)
  const who = speaker.trim()

  const counts = useMemo(
    () => countTakes(files.map((f) => ({ speaker: f.speaker || "sin nombre", prompt: promptFromFilename(f.name) ?? "otras" }))),
    [files],
  )
  const mine = counts[who || "sin nombre"] ?? {}
  const done = Object.values(mine).reduce((a, n) => a + n, 0)
  const scripted = script ? nextScriptItem(script, mine, skip) : null
  const prompt: { id: string; text: string } = scripted ?? promptFor(done + skip)
  const progress = script ? scriptProgress(script, mine) : []
  const scriptDone = !!script && scripted == null

  const onRecorded = async (blob: Blob, filename: string) => {
    const ext = filename.split(".").pop() ?? "webm"
    const name = guidedFilename(prompt.id, ext)
    // Las tomas de una placa llegan sin ganancia: umbral de volumen más bajo.
    const quality = device && check === checkTake ? await checkTake(blob, DEVICE_MIN_RMS) : await check(blob)
    setLast(quality)
    if (quality && !quality.ok) {
      setPending({ blob, filename: name, quality })
      return
    }
    await upload(blob, name)
  }

  return (
    <div className="space-y-2" data-testid="ww-guided">
      {!who && (
        <p className="text-center text-xs text-amber-300">Escribe quién graba: así se cuentan las tomas por persona y se reserva gente entera para la prueba.</p>
      )}
      {progress.length > 0 && (
        <div className="grid gap-2 sm:grid-cols-3" data-testid="ww-script-progress">
          {progress.map((b) => (
            <div key={b.block} className={`rounded-md border px-2.5 py-1.5 ${scripted?.block === b.block ? "border-primary bg-primary/5" : "border-border"}`}>
              <p className="flex justify-between text-xs">
                <span className="font-medium">{b.title}</span>
                <span className="tabular-nums text-muted-foreground">{b.done}/{b.target}</span>
              </p>
              <div className="mt-1 h-1.5 overflow-hidden rounded bg-muted">
                <div className={`h-full ${b.done >= b.target ? "bg-emerald-500" : "bg-primary"}`} style={{ width: `${(b.done / Math.max(1, b.target)) * 100}%` }} />
              </div>
            </div>
          ))}
        </div>
      )}
      {scriptDone && (
        <p className="flex items-center justify-center gap-1.5 rounded-md bg-emerald-500/10 px-3 py-2 text-sm text-emerald-200">
          <CheckCircle2 size={14} /> Guion completo{who ? ` para ${who}` : ""}. Que lo haga otra persona de la casa, o sigue con tomas libres.
        </p>
      )}
      <div className="rounded-md bg-primary/10 px-3 py-2 text-center">
        <p className="text-xs text-muted-foreground">
          {scripted ? `${scripted.blockTitle} · ${(mine[scripted.id] ?? 0) + 1} de ${scripted.target}` : `Toma ${done + 1}${who ? ` de ${who}` : ""} · indicación`}
        </p>
        <p className="text-base font-medium" data-testid="ww-prompt">{scripted?.block === "D" ? `Di: «${prompt.text}»` : prompt.text}</p>
        <button type="button" onClick={() => setSkip((n) => n + 1)} className="mt-1 inline-flex items-center gap-1 text-xs text-muted-foreground hover:underline">
          <SkipForward size={11} /> {script ? "Saltar esta línea" : "Otra indicación"}
        </button>
      </div>
      {device ? (
        <DeviceRecorder device={device} mode="take" disabled={disabled || !!pending} onRecorded={onRecorded} />
      ) : (
        <SampleRecorder mode="take" disabled={disabled || !!pending} onRecorded={onRecorded} />
      )}
      {pending && (
        <div className="space-y-2 rounded-md border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200" role="alert">
          <p className="flex items-start gap-1.5"><AlertTriangle size={13} className="mt-0.5 shrink-0" /> Esta toma no se ha subido:</p>
          <ul className="list-disc pl-6">{pending.quality.issues.map((i) => <li key={i}>{i}</li>)}</ul>
          <div className="flex gap-2">
            <button type="button" onClick={() => setPending(null)} className="rounded-md bg-primary px-2 py-1 text-primary-foreground">Repetirla</button>
            <button
              type="button"
              onClick={() => {
                const p = pending
                setPending(null)
                void upload(p.blob, p.filename)
              }}
              className="rounded-md border border-border px-2 py-1"
            >
              Subirla igualmente
            </button>
          </div>
        </div>
      )}
      {!pending && last?.ok && (
        <p className="flex items-center justify-center gap-1 text-xs text-emerald-300"><CheckCircle2 size={12} /> Última toma correcta ({last.seconds.toFixed(1)} s)</p>
      )}
      <p className="flex items-start justify-center gap-1.5 text-center text-xs text-muted-foreground">
        <Lightbulb size={13} className="mt-0.5 shrink-0 text-amber-300" />
        Sigue la indicación de cada toma: la variedad (distancia, volumen, tono, ruido) importa más que la cantidad.
      </p>
      {Object.keys(counts).length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-[11px]" data-testid="ww-take-counts">
            <thead>
              <tr className="text-left text-muted-foreground">
                <th className="px-1 py-0.5">Persona</th>
                {GUIDED_PROMPTS.map((p) => <th key={p.id} className="px-1 py-0.5" title={p.text}>{p.id}</th>)}
                <th className="px-1 py-0.5">otras</th>
                <th className="px-1 py-0.5">Total</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(counts).map(([person, byPrompt]) => (
                <tr key={person} className="border-t border-border/50">
                  <td className="px-1 py-0.5">{person}</td>
                  {GUIDED_PROMPTS.map((p) => <td key={p.id} className="px-1 py-0.5 text-center">{byPrompt[p.id] ?? ""}</td>)}
                  <td className="px-1 py-0.5 text-center">{byPrompt.otras ?? ""}</td>
                  <td className="px-1 py-0.5 text-center font-medium">{Object.values(byPrompt).reduce((a, n) => a + n, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
