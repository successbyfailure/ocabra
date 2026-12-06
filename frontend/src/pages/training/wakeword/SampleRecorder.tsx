import { useEffect, useRef, useState } from "react"
import { Loader2, Mic, Square } from "lucide-react"
import { toast } from "sonner"
import { pickRecorderMimeType, stopRecorderStream } from "@/lib/chatAudio"

/** Duración de una toma de la palabra (ms) y paso de la cuenta atrás. */
export const TAKE_MS = 2500
const COUNTDOWN_STEP_MS = 600

type Phase = "idle" | "countdown" | "now" | "recording" | "saving"

function extFor(mime: string): string {
  if (mime.includes("ogg")) return "ogg"
  if (mime.includes("mp4")) return "m4a"
  if (mime.includes("wav")) return "wav"
  return "webm"
}

/**
 * Grabador del navegador al estilo Wake Word Collective.
 *
 * - ``mode="take"``: cuenta atrás corta, «¡Ahora!» en verde y una toma de
 *   ~2,5 s que se sube sola.
 * - ``mode="long"``: grabación libre (audio de la casa) con empezar/parar.
 */
export function SampleRecorder({
  mode,
  disabled,
  onRecorded,
}: {
  mode: "take" | "long"
  disabled?: boolean
  onRecorded: (blob: Blob, filename: string) => Promise<void>
}) {
  const [phase, setPhase] = useState<Phase>("idle")
  const [count, setCount] = useState(3)
  const [seconds, setSeconds] = useState(0)
  const streamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timers = useRef<number[]>([])

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearTimeout(t))
    timers.current = []
  }

  useEffect(
    () => () => {
      clearTimers()
      if (recorderRef.current?.state === "recording") recorderRef.current.stop()
      stopRecorderStream(streamRef.current)
    },
    [],
  )

  const getStream = async (): Promise<MediaStream | null> => {
    if (streamRef.current?.active) return streamRef.current
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      toast.error("Tu navegador no permite grabar audio")
      return null
    }
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      })
      return streamRef.current
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo acceder al micrófono")
      return null
    }
  }

  const startRecorder = (stream: MediaStream) => {
    const mime = pickRecorderMimeType()
    const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream)
    const chunks: Blob[] = []
    recorder.ondataavailable = (e) => {
      if (e.data?.size) chunks.push(e.data)
    }
    recorder.onstop = async () => {
      if (!chunks.length) {
        setPhase("idle")
        return
      }
      setPhase("saving")
      const type = recorder.mimeType || "audio/webm"
      const blob = new Blob(chunks, { type })
      try {
        await onRecorded(blob, `${mode === "take" ? "toma" : "casa"}-${Date.now()}.${extFor(type)}`)
      } catch (e) {
        toast.error(e instanceof Error ? e.message : "No se pudo subir la grabación")
      } finally {
        setPhase("idle")
      }
    }
    recorderRef.current = recorder
    recorder.start()
  }

  const stop = () => {
    clearTimers()
    if (recorderRef.current?.state === "recording") recorderRef.current.stop()
  }

  const startTake = async () => {
    const stream = await getStream()
    if (!stream) return
    clearTimers()
    setPhase("countdown")
    setCount(3)
    for (let i = 1; i < 3; i++) timers.current.push(window.setTimeout(() => setCount(3 - i), i * COUNTDOWN_STEP_MS))
    timers.current.push(
      window.setTimeout(() => {
        startRecorder(stream)
        setPhase("now")
        timers.current.push(window.setTimeout(stop, TAKE_MS))
      }, 3 * COUNTDOWN_STEP_MS),
    )
  }

  const startLong = async () => {
    const stream = await getStream()
    if (!stream) return
    startRecorder(stream)
    setPhase("recording")
    setSeconds(0)
    const tick = () => {
      setSeconds((s) => s + 1)
      timers.current.push(window.setTimeout(tick, 1000))
    }
    timers.current.push(window.setTimeout(tick, 1000))
  }

  const busy = phase !== "idle"
  const circle =
    phase === "now" || phase === "recording"
      ? "bg-emerald-500 text-white shadow-[0_0_0_10px_rgba(16,185,129,0.25)]"
      : phase === "countdown"
        ? "bg-amber-500/80 text-black"
        : "bg-primary text-primary-foreground hover:bg-primary/90"

  return (
    <div className="flex flex-col items-center gap-2 py-2">
      <button
        type="button"
        aria-label={mode === "take" ? "Grabar una toma" : phase === "recording" ? "Parar" : "Grabar audio de la casa"}
        disabled={disabled || phase === "saving" || (mode === "take" && busy)}
        onClick={() => {
          if (mode === "take") void startTake()
          else if (phase === "recording") stop()
          else void startLong()
        }}
        className={`flex h-28 w-28 items-center justify-center rounded-full text-lg font-semibold transition-all disabled:opacity-50 ${circle}`}
      >
        {phase === "countdown" && <span className="text-4xl">{count}</span>}
        {phase === "now" && <span>¡Ahora!</span>}
        {phase === "recording" && (
          <span className="flex flex-col items-center text-sm">
            <Square size={22} /> {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}
          </span>
        )}
        {phase === "saving" && <Loader2 size={28} className="animate-spin" />}
        {phase === "idle" && <Mic size={36} />}
      </button>
      <p className="text-center text-xs text-muted-foreground">
        {mode === "take"
          ? phase === "now"
            ? "Di la palabra ahora"
            : "Pulsa, espera al verde y di la palabra una vez"
          : phase === "recording"
            ? "Grabando: habla con normalidad, pon la tele… pulsa para parar"
            : "Pulsa para grabar unos minutos de la casa sin decir la palabra"}
      </p>
    </div>
  )
}
