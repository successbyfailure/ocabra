// Recorte de una prueba de voz para añadirla como toma (lógica pura + WAV).
//
// El entrenador recorta cada positiva a sus últimos 3,2 s al aumentarla: una
// prueba de 10 s subida tal cual perdería la palabra. Se recorta una ventana
// de ~2,5 s alrededor de donde el modelo reaccionó (el modelo de streaming
// sube al acabar la palabra) o, si apenas reaccionó, del tramo con más voz.

import type { WakewordTestResult } from "@/types/wakeword"
import { decodeTake } from "./recordingQuality"

export const TAKE_WINDOW_S = 2.5
/** Antes del pico: la palabra termina justo cuando el modelo reacciona. */
const BEFORE_PEAK_S = 2.0
/** Por debajo de esto el pico no dice dónde estaba la palabra. */
const MIN_USEFUL_PROB = 0.1

/** Ventana [inicio, fin] en segundos dentro de una grabación de ``duration`` s. */
export function clampWindow(center: number, duration: number, before = BEFORE_PEAK_S, len = TAKE_WINDOW_S): [number, number] {
  if (duration <= len) return [0, duration]
  let start = center - before
  start = Math.max(0, Math.min(duration - len, start))
  return [start, start + len]
}

/** Instante del pico de probabilidad, o null si el modelo apenas reaccionó. */
export function probabilityPeak(result: Pick<WakewordTestResult, "probabilities">): number | null {
  let best: [number, number] | null = null
  for (const p of result.probabilities) if (!best || p[1] > best[1]) best = p
  return best && best[1] >= MIN_USEFUL_PROB ? best[0] : null
}

/** Centro (s) del tramo de ``len`` s con más energía. */
export function energyCenter(samples: Float32Array, sampleRate: number, len = TAKE_WINDOW_S): number {
  const duration = samples.length / sampleRate
  if (duration <= len) return duration / 2
  const hop = Math.max(1, Math.round(sampleRate * 0.05))
  const frames: number[] = []
  for (let i = 0; i + hop <= samples.length; i += hop) {
    let e = 0
    for (let j = i; j < i + hop; j++) e += samples[j] * samples[j]
    frames.push(e)
  }
  const win = Math.max(1, Math.round((len * sampleRate) / hop))
  let sum = frames.slice(0, win).reduce((a, b) => a + b, 0)
  let best = sum
  let bestStart = 0
  for (let i = win; i < frames.length; i++) {
    sum += frames[i] - frames[i - win]
    if (sum > best) {
      best = sum
      bestStart = i - win + 1
    }
  }
  return (bestStart * hop) / sampleRate + len / 2
}

/** WAV PCM 16 bits mono. */
export function encodeWav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const text = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i))
  }
  text(0, "RIFF")
  view.setUint32(4, 36 + samples.length * 2, true)
  text(8, "WAVE")
  text(12, "fmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  text(36, "data")
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return buffer
}

/**
 * Toma lista para subir: el trozo con la palabra en WAV, o la grabación
 * entera si el navegador no puede decodificarla (``cropped: false``).
 */
export async function cropTestTake(blob: Blob, result: WakewordTestResult | null): Promise<{ blob: Blob; cropped: boolean; ext: string }> {
  const decoded = await decodeTake(blob)
  if (!decoded) return { blob, cropped: false, ext: blob.type.includes("wav") ? "wav" : "webm" }
  const { samples, sampleRate } = decoded
  const duration = samples.length / sampleRate
  const peak = result ? probabilityPeak(result) : null
  const [start, end] = peak != null ? clampWindow(peak, duration) : clampWindow(energyCenter(samples, sampleRate), duration, TAKE_WINDOW_S / 2)
  const piece = samples.slice(Math.floor(start * sampleRate), Math.ceil(end * sampleRate))
  return { blob: new Blob([encodeWav(piece, sampleRate)], { type: "audio/wav" }), cropped: true, ext: "wav" }
}
