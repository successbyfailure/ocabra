// Control de calidad de cada toma en el navegador (antes de subirla) y las
// indicaciones que rotan en la grabación guiada.

export interface TakeQuality {
  ok: boolean
  /** Problemas en castellano, para enseñar tal cual. */
  issues: string[]
  seconds: number
  /** RMS de la ventana más fuerte (0–1). */
  peakRms: number
  /** Fracción de muestras saturadas. */
  clipping: number
}

/** Umbrales: por debajo de MIN_RMS casi no se oye la voz; por encima de MAX_CLIPPING satura. */
export const MIN_SECONDS = 0.6
export const MAX_SECONDS = 15
export const MIN_RMS = 0.015
/** Placas: graban en crudo, sin la ganancia del navegador (la BOX-3 da ~−70 dBFS
 *  en silencio y la voz a un metro queda muy por debajo de MIN_RMS). Es el audio
 *  que oirá ``micro_wake_word``, así que no se amplifica: se exige menos. */
export const DEVICE_MIN_RMS = 0.004
export const MAX_CLIPPING = 0.002
const WINDOW_S = 0.05

/** Mide duración, volumen (RMS de la ventana más fuerte) y saturación de una toma mono. */
export function assessTake(samples: Float32Array, sampleRate: number, minRms = MIN_RMS): TakeQuality {
  const seconds = sampleRate > 0 ? samples.length / sampleRate : 0
  const win = Math.max(1, Math.round(sampleRate * WINDOW_S))
  let peakRms = 0
  let clipped = 0
  for (let start = 0; start < samples.length; start += win) {
    let sum = 0
    const end = Math.min(samples.length, start + win)
    for (let i = start; i < end; i++) {
      const v = samples[i]
      sum += v * v
      if (Math.abs(v) >= 0.99) clipped++
    }
    const rms = Math.sqrt(sum / Math.max(1, end - start))
    if (rms > peakRms) peakRms = rms
  }
  const clipping = samples.length ? clipped / samples.length : 0
  const issues: string[] = []
  if (seconds < MIN_SECONDS) issues.push("Demasiado corta: la grabación se cortó antes de tiempo.")
  if (seconds > MAX_SECONDS) issues.push("Demasiado larga: una toma es decir la palabra una vez.")
  if (peakRms < minRms) issues.push("Casi no se oye: acércate un poco o habla más alto.")
  if (clipping > MAX_CLIPPING) issues.push("Satura: el micrófono está demasiado cerca o muy alto.")
  return { ok: issues.length === 0, issues, seconds, peakRms, clipping }
}

/** Decodifica la toma (webm/ogg/wav) a muestras mono; null si el navegador no puede. */
export async function decodeTake(blob: Blob): Promise<{ samples: Float32Array; sampleRate: number } | null> {
  const Ctx = (globalThis as { AudioContext?: typeof AudioContext; webkitAudioContext?: typeof AudioContext }).AudioContext ??
    (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Ctx || typeof blob.arrayBuffer !== "function") return null
  const ctx = new Ctx()
  try {
    const buffer = await ctx.decodeAudioData(await blob.arrayBuffer())
    return { samples: buffer.getChannelData(0), sampleRate: buffer.sampleRate }
  } catch {
    return null
  } finally {
    void ctx.close().catch(() => undefined)
  }
}

/** Indicaciones que rotan entre tomas: distancia, volumen, tono y ruido. */
export const GUIDED_PROMPTS: { id: string; text: string }[] = [
  { id: "normal", text: "Normal, a un metro" },
  { id: "lejos", text: "Desde lejos (3–4 m)" },
  { id: "bajito", text: "Bajito, casi en voz baja" },
  { id: "alto", text: "Más alto de lo normal" },
  { id: "rapido", text: "Deprisa" },
  { id: "despacio", text: "Despacio, separando sílabas" },
  { id: "pregunta", text: "Con otro tono (como una pregunta)" },
  { id: "espaldas", text: "De espaldas al micrófono" },
  { id: "ruido", text: "Con ruido de fondo (tele, música, grifo…)" },
]

/** Indicación para la toma número ``n`` (0, 1, 2…) de una persona. */
export function promptFor(n: number): { id: string; text: string } {
  return GUIDED_PROMPTS[((n % GUIDED_PROMPTS.length) + GUIDED_PROMPTS.length) % GUIDED_PROMPTS.length]
}

/** Recuento de tomas por persona e indicación: ``{persona: {indicación: n}}``. */
export function countTakes(takes: { speaker: string; prompt: string }[]): Record<string, Record<string, number>> {
  const out: Record<string, Record<string, number>> = {}
  for (const t of takes) {
    const bySpeaker = (out[t.speaker] ??= {})
    bySpeaker[t.prompt] = (bySpeaker[t.prompt] ?? 0) + 1
  }
  return out
}

/** Nombre de fichero de una toma guiada: lleva la indicación para poder contarla después. */
export function guidedFilename(promptId: string, ext: string, now = Date.now()): string {
  return `toma-${promptId}-${now}.${ext}`
}

/** Indicación de una toma a partir de su nombre (``toma-lejos-123.webm`` → «lejos»), o null. */
export function promptFromFilename(name: string): string | null {
  const m = name.match(/^toma-([a-z]+)-\d+/)
  return m && GUIDED_PROMPTS.some((p) => p.id === m[1]) ? m[1] : null
}
