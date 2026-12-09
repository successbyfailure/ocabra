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

/** Indicación de una toma a partir de su nombre (``toma-lejos-123.webm`` → «lejos»,
 *  ``toma-a_pregunta-123.wav`` → «a_pregunta» del guion), o null. */
export function promptFromFilename(name: string): string | null {
  const m = name.match(/^toma-([a-z0-9_]+)-\d+/)
  if (!m) return null
  return GUIDED_PROMPTS.some((p) => p.id === m[1]) || /^[a-z]_[a-z0-9_]+$/.test(m[1]) ? m[1] : null
}

// ── Guion de grabación por bloques ────────────────────────────────────────────

/** Una línea del guion: cuántas tomas de qué, en qué bloque. */
export interface ScriptItem {
  /** «a_pregunta»: la letra del bloque, «_» y la indicación (va en el nombre del fichero). */
  id: string
  block: string
  blockTitle: string
  /** Lo que se le pide a quien graba. */
  text: string
  target: number
  optional?: boolean
}

/** Guion de la palabra: A de cerca variando el tono, B de lejos, F susurrando (opcional). */
export function positiveScript(word: string): ScriptItem[] {
  const w = word.trim() || "la palabra"
  const a = "A · De cerca (1 metro)"
  const b = "B · De lejos (unos 3 metros)"
  const f = "F · Susurrando (opcional)"
  return [
    { id: "a_normal", block: "A", blockTitle: a, text: `«${w}» con voz normal`, target: 3 },
    { id: "a_pregunta", block: "A", blockTitle: a, text: `Como pregunta: «¿${w}?»`, target: 2 },
    { id: "a_rapido", block: "A", blockTitle: a, text: `«${w}» deprisa`, target: 2 },
    { id: "a_bajo", block: "A", blockTitle: a, text: `«${w}» cansado o en voz baja`, target: 2 },
    { id: "a_llamar", block: "A", blockTitle: a, text: `«${w}» como llamando a alguien`, target: 1 },
    { id: "b_normal", block: "B", blockTitle: b, text: `«${w}» con voz normal, desde lejos`, target: 7 },
    { id: "b_alto", block: "B", blockTitle: b, text: `«${w}» un poco más alto, como desde otra parte de la habitación`, target: 3 },
    { id: "f_susurro", block: "F", blockTitle: f, text: `«${w}» susurrando, a un metro`, target: 5, optional: true },
  ]
}

/** «Oye, Pepa» → «oye_pepa» (para el id: solo minúsculas sin tildes, números y «_»). */
export function phraseSlug(text: string): string {
  return text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 30)
}

/** Guion de frases parecidas: cada frase una vez por persona (bloque D). */
export function nearMissScript(phrases: string[]): ScriptItem[] {
  const title = "D · Frases que NO deben activarla (1 metro)"
  const seen = new Set<string>()
  const out: ScriptItem[] = []
  for (const phrase of phrases) {
    const slug = phraseSlug(phrase)
    if (!slug || seen.has(slug)) continue
    seen.add(slug)
    out.push({ id: `d_${slug}`, block: "D", blockTitle: title, text: phrase, target: 1 })
  }
  return out
}

/** La siguiente línea pendiente del guion para una persona (``skip`` salta pendientes);
 *  null si ya hizo todas las obligatorias y las opcionales. */
export function nextScriptItem(script: ScriptItem[], done: Record<string, number>, skip = 0): ScriptItem | null {
  const pending = script.filter((item) => (done[item.id] ?? 0) < item.target)
  if (pending.length === 0) return null
  const required = pending.filter((item) => !item.optional)
  const order = required.length ? [...required, ...pending.filter((item) => item.optional)] : pending
  return order[((skip % order.length) + order.length) % order.length]
}

/** Progreso por bloque: ``[{block, title, done, target, optional}]`` (lo hecho no pasa del objetivo). */
export function scriptProgress(script: ScriptItem[], done: Record<string, number>) {
  const blocks: { block: string; title: string; done: number; target: number; optional: boolean }[] = []
  for (const item of script) {
    let row = blocks.find((b) => b.block === item.block)
    if (!row) {
      row = { block: item.block, title: item.blockTitle, done: 0, target: 0, optional: !!item.optional }
      blocks.push(row)
    }
    row.done += Math.min(done[item.id] ?? 0, item.target)
    row.target += item.target
    row.optional = row.optional && !!item.optional
  }
  return blocks
}


/** Minutos de ruido de la casa que recomienda el guion (bloque E). */
export const AMBIENT_TARGET_MIN = 15

export type BlockState = "done" | "partial" | "todo" | "optional"

/** Estado de un bloque del guion para una persona (o el ruido de la casa). */
export interface BlockStatus {
  block: string
  title: string
  optional: boolean
  /** Por persona: hechas y objetivo (el ruido de la casa no va por persona). */
  people: { speaker: string; done: number; target: number }[]
  state: BlockState
}

/**
 * Estado del guion de una palabra a partir de las tomas subidas: por bloque
 * (A, B, F de la palabra; D de las frases parecidas) y persona. Un bloque está
 * hecho si al menos una persona lo completó; «partial» si alguien empezó.
 */
export function contributionStatus(
  positiveCounts: Record<string, Record<string, number>>,
  nearCounts: Record<string, Record<string, number>>,
  positive: ScriptItem[],
  near: ScriptItem[],
): BlockStatus[] {
  const blocks: BlockStatus[] = []
  const add = (counts: Record<string, Record<string, number>>, script: ScriptItem[]) => {
    for (const row of scriptProgress(script, {})) {
      const items = script.filter((s) => s.block === row.block)
      const people = Object.entries(counts)
        .map(([speaker, done]) => ({
          speaker,
          done: items.reduce((a, s) => a + Math.min(done[s.id] ?? 0, s.target), 0),
          target: row.target,
        }))
        .filter((p) => p.done > 0)
        .sort((a, b) => b.done - a.done)
      const complete = people.some((p) => p.done >= p.target)
      const state: BlockState = complete ? "done" : people.length ? "partial" : row.optional ? "optional" : "todo"
      blocks.push({ block: row.block, title: row.title, optional: row.optional, people, state })
    }
  }
  add(positiveCounts, positive)
  if (near.length) add(nearCounts, near)
  const order = ["A", "B", "D", "F"]
  return blocks.sort((a, b) => order.indexOf(a.block) - order.indexOf(b.block))
}