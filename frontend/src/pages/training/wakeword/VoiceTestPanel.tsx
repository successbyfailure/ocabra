import { useEffect, useRef, useState } from "react"
import { Loader2, Mic, Square, Upload } from "lucide-react"
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { toast } from "sonner"
import { api } from "@/api/client"
import { pickRecorderMimeType, stopRecorderStream } from "@/lib/chatAudio"
import type { WakewordTestResult } from "@/types/wakeword"

export const TEST_MIN_S = 3
export const TEST_MAX_S = 10

/** «Se activó 2 veces (a 1,2 s y 4,5 s)» o «No se activó: máximo 0,43 con umbral 0,95». */
export function testSummary(result: WakewordTestResult, fallbackCutoff: number | null): string {
  const cutoff = result.cutoff ?? fallbackCutoff
  const fmt = (t: number) => `${t.toLocaleString(undefined, { maximumFractionDigits: 1 })} s`
  if (result.detections.length) {
    const n = result.detections.length
    return `Se activó ${n === 1 ? "una vez" : `${n} veces`} (a ${result.detections.map(fmt).join(", ")}).`
  }
  const max = result.probabilities.reduce((m, [, p]) => Math.max(m, p), 0)
  return `No se activó: probabilidad máxima ${max.toFixed(2)}${cutoff != null ? ` con el umbral en ${cutoff.toFixed(2)}` : ""}.`
}

/** «Probar con tu voz»: graba 3–10 s, lo pasa por el modelo y pinta la probabilidad en el tiempo. */
export function VoiceTestPanel({ jobId, cutoff }: { jobId: string; cutoff: number | null }) {
  const [phase, setPhase] = useState<"idle" | "recording" | "sending">("idle")
  const [seconds, setSeconds] = useState(0)
  const [result, setResult] = useState<WakewordTestResult | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timerRef = useRef<number | null>(null)
  const startedRef = useRef(0)

  const stopTimer = () => {
    if (timerRef.current) window.clearInterval(timerRef.current)
    timerRef.current = null
  }

  useEffect(
    () => () => {
      stopTimer()
      if (recorderRef.current?.state === "recording") recorderRef.current.stop()
      stopRecorderStream(streamRef.current)
    },
    [],
  )

  const send = async (blob: Blob, filename?: string) => {
    setPhase("sending")
    try {
      setResult(await api.training.wakeword.jobs.test(jobId, blob, filename))
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo probar el modelo")
    } finally {
      setPhase("idle")
    }
  }

  const start = async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      toast.error("Tu navegador no permite grabar audio")
      return
    }
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo acceder al micrófono")
      return
    }
    const mime = pickRecorderMimeType()
    const recorder = mime ? new MediaRecorder(streamRef.current, { mimeType: mime }) : new MediaRecorder(streamRef.current)
    const chunks: Blob[] = []
    recorder.ondataavailable = (e) => e.data?.size && chunks.push(e.data)
    recorder.onstop = () => {
      stopTimer()
      stopRecorderStream(streamRef.current)
      streamRef.current = null
      if (chunks.length) void send(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }))
      else setPhase("idle")
    }
    recorderRef.current = recorder
    recorder.start()
    startedRef.current = Date.now()
    setSeconds(0)
    setResult(null)
    setPhase("recording")
    timerRef.current = window.setInterval(() => {
      const s = Math.floor((Date.now() - startedRef.current) / 1000)
      setSeconds(s)
      if (s >= TEST_MAX_S && recorder.state === "recording") recorder.stop()
    }, 250)
  }

  const stop = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop()
  }

  const effectiveCutoff = result?.cutoff ?? cutoff
  const rows = (result?.probabilities ?? []).map(([t, p]) => ({ t, p }))

  return (
    <div className="space-y-3 rounded-md border border-border p-3" data-testid="ww-voice-test">
      <div>
        <h4 className="text-sm font-medium">Probar con tu voz</h4>
        <p className="text-xs text-muted-foreground">
          Graba entre {TEST_MIN_S} y {TEST_MAX_S} segundos diciendo la palabra (y, si quieres, frases parecidas): el servidor lo
          pasa por el modelo con el umbral servido y te enseña cuándo se habría activado.
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {phase === "recording" ? (
          <button
            type="button"
            onClick={stop}
            disabled={seconds < TEST_MIN_S}
            className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 text-sm text-white disabled:opacity-60"
          >
            <Square size={14} /> {seconds < TEST_MIN_S ? `Grabando… ${seconds} s` : `Parar (${seconds} s)`}
          </button>
        ) : (
          <button
            type="button"
            onClick={() => void start()}
            disabled={phase === "sending"}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
          >
            {phase === "sending" ? <Loader2 size={14} className="animate-spin" /> : <Mic size={14} />} Grabar y probar
          </button>
        )}
        <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted">
          <Upload size={14} /> Subir un audio (≤15 s)
          <input
            type="file"
            accept="audio/*,.wav,.mp3,.ogg,.webm"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              e.target.value = ""
              if (f) void send(f, f.name)
            }}
          />
        </label>
      </div>
      {result && (
        <>
          <p className="text-sm" data-testid="ww-test-summary">{testSummary(result, cutoff)}</p>
          {rows.length > 1 && (
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rows} margin={{ top: 5, right: 10, bottom: 15, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="t" type="number" fontSize={11} domain={["dataMin", "dataMax"]} unit=" s"
                    label={{ value: "tiempo", position: "insideBottom", offset: -8, fontSize: 11 }} />
                  <YAxis fontSize={11} domain={[0, 1]} />
                  <Tooltip formatter={(v: number) => v.toFixed(2)} labelFormatter={(t: number) => `${t.toFixed(2)} s`} />
                  {effectiveCutoff != null && (
                    <ReferenceLine y={effectiveCutoff} stroke="#f59e0b" strokeDasharray="4 3" label={{ value: "umbral", fontSize: 10, fill: "#f59e0b", position: "insideTopRight" }} />
                  )}
                  {result.detections.map((t) => (
                    <ReferenceLine key={t} x={t} stroke="#34d399" />
                  ))}
                  <Line type="monotone" dataKey="p" name="probabilidad" stroke="#60a5fa" dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
          <p className="text-[11px] text-muted-foreground">
            Línea naranja: umbral; verdes: activaciones{result.window ? ` (ventana de ${result.window} pasos)` : ""}.
          </p>
        </>
      )}
    </div>
  )
}
