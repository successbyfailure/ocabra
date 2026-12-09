// Cliente tipado de /ocabra/training/wakeword/* — palabras de activación.
//
// El backend es nuevo: las respuestas se normalizan aquí (snake_case o
// camelCase, campos que falten → null/[]) para que la UI no dependa de la
// forma exacta.

import { httpFetch, raiseForStatus, request, sseUrl } from "@/api/http"
import { isRecord, type AnyRecord } from "@/api/_helpers"
import { remotePath } from "@/lib/remoteNode"
import type {
  WakewordBoard,
  WakewordBoardPins,
  WakewordDevice,
  WakewordDeviceGain,
  WakewordGainAdvice,
  WakewordLevels,
  WakewordJob,
  WakewordJobCreate,
  WakewordJobStatus,
  WakewordLibraryItem,
  WakewordPreviewClip,
  WakewordPreviewRequest,
  WakewordReport,
  WakewordResources,
  WakewordRocPoint,
  WakewordSampleFile,
  WakewordSampleKind,
  WakewordSampleSet,
  WakewordSourceExample,
  WakewordSourceResult,
  WakewordUploadResult,
  WakewordConfig,
  WakewordEstimate,
  WakewordTestResult,
} from "@/types/wakeword"

const BASE_PATH = "/ocabra/training/wakeword"
const enc = encodeURIComponent

const camel = (key: string) => key.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase())

/** Valor de ``key`` (snake_case) o de su versión camelCase. */
function pick(raw: AnyRecord, key: string): unknown {
  return raw[key] ?? raw[camel(key)]
}
function str(raw: AnyRecord, key: string): string | null {
  const v = pick(raw, key)
  return v == null ? null : String(v)
}
function numOrNull(raw: AnyRecord, key: string): number | null {
  const v = pick(raw, key)
  if (v == null || v === "") return null
  const n = Number(v)
  return Number.isFinite(n) ? n : null
}
function boolOrNull(raw: AnyRecord, key: string): boolean | null {
  const v = pick(raw, key)
  return v == null ? null : Boolean(v)
}
function list(raw: unknown): unknown[] {
  return Array.isArray(raw) ? raw : []
}
function records(raw: unknown): AnyRecord[] {
  return list(raw).filter(isRecord)
}
/** Lista directa o envuelta en ``{key: [...]}`` / ``{items: [...]}``. */
function unwrap(raw: unknown, key: string): unknown[] {
  if (Array.isArray(raw)) return raw
  if (isRecord(raw)) return list(raw[key] ?? raw.items ?? raw.data)
  return []
}

const NON_COMMERCIAL_RE = /\bNC\b|non[- ]?commercial|no comercial|research|investigaci/i

export function isNonCommercial(license: string | null | undefined): boolean {
  return !!license && NON_COMMERCIAL_RE.test(license)
}

export function normalizeRoc(raw: unknown): WakewordRocPoint[] {
  return records(raw)
    .map((p) => ({ cutoff: Number(p.cutoff), frr: Number(p.frr), faph: Number(p.faph ?? p.fa_per_hour) }))
    .filter((p) => Number.isFinite(p.cutoff) && Number.isFinite(p.frr) && Number.isFinite(p.faph))
    .sort((a, b) => a.cutoff - b.cutoff)
}

/** Peores casos de la evaluación (``[{file: "<carpeta>/<nombre>", score}]``); los trabajos antiguos no los traen. */
function sourceExamples(raw: unknown): WakewordSourceExample[] {
  return records(raw)
    .map((x) => ({ file: String(x.file ?? ""), score: Number(x.score) }))
    .filter((x) => /^(seen|holdout|adversarial)\/[^/]+$/.test(x.file) && Number.isFinite(x.score))
}

function sourceResult(source: string, raw: unknown): WakewordSourceResult {
  if (typeof raw === "number") return { source, recall: raw, count: null }
  const r = isRecord(raw) ? raw : {}
  const recall = numOrNull(r, "recall") ?? numOrNull(r, "accuracy") ?? numOrNull(r, "accept_rate")
  return {
    source: String(r.source ?? r.name ?? source),
    recall,
    count: numOrNull(r, "count") ?? numOrNull(r, "clips") ?? numOrNull(r, "total"),
    false_accept: numOrNull(r, "false_accept") ?? numOrNull(r, "false_accept_rate"),
    examples: sourceExamples(r.examples),
    extra: r,
  }
}

export function normalizeReport(raw: unknown): WakewordReport | null {
  if (!isRecord(raw)) return null
  const bySourceRaw = pick(raw, "by_source")
  const bySource = Array.isArray(bySourceRaw)
    ? bySourceRaw.map((item, i) => sourceResult(String(isRecord(item) ? (item.source ?? item.name ?? i) : i), item))
    : isRecord(bySourceRaw)
      ? Object.entries(bySourceRaw).map(([k, v]) => sourceResult(k, v))
      : []
  return {
    probability_cutoff: numOrNull(raw, "probability_cutoff"),
    expected_faph: numOrNull(raw, "expected_faph"),
    expected_frr: numOrNull(raw, "expected_frr"),
    target_faph: numOrNull(raw, "target_faph"),
    roc: normalizeRoc(raw.roc),
    by_source: bySource,
    tflite_bytes: numOrNull(raw, "tflite_bytes"),
    seconds: numOrNull(raw, "seconds"),
    served_cutoff: numOrNull(raw, "served_cutoff"),
    raw,
  }
}

const STATUSES: WakewordJobStatus[] = ["queued", "preparing", "training", "completed", "failed", "cancelled"]

export function normalizeJob(raw: unknown): WakewordJob {
  const r = isRecord(raw) ? raw : {}
  const status = String(r.status ?? "queued") as WakewordJobStatus
  const config = pick(r, "config")
  const progress = pick(r, "progress")
  const curve = pick(r, "curve")
  const artifacts = pick(r, "artifacts")
  return {
    id: String(r.id ?? ""),
    name: str(r, "name"),
    wakeWord: str(r, "wake_word") ?? str(r, "name") ?? "",
    slug: str(r, "slug"),
    language: str(r, "language") ?? "es",
    config: (isRecord(config) ? config : {}) as Partial<WakewordConfig>,
    gpu: numOrNull(r, "gpu"),
    status: STATUSES.includes(status) ? status : "queued",
    phase: str(r, "phase"),
    progress: isRecord(progress) ? progress : null,
    curve: isRecord(curve) ? (curve as WakewordJob["curve"]) : null,
    report: normalizeReport(pick(r, "report")),
    artifacts: isRecord(artifacts) ? artifacts : null,
    publicUrl: str(r, "public_url"),
    publicToken: str(r, "public_token"),
    esphomeYaml: str(r, "esphome_yaml"),
    parentId: str(r, "parent_id"),
    error: str(r, "error"),
    trainerUpdates: list(pick(r, "trainer_updates"))
      .filter(isRecord)
      .map((u) => ({ version: numOrNull(u, "version") ?? 0, text: str(u, "text") ?? "", needsUserTakes: u.needs_user_takes === true })),
    createdAt: str(r, "created_at"),
    startedAt: str(r, "started_at"),
    finishedAt: str(r, "finished_at"),
  }
}

function libraryItem(raw: AnyRecord, kindHint: string | null): WakewordLibraryItem {
  const license = str(raw, "license")
  return {
    id: String(raw.id ?? raw.key ?? raw.name ?? ""),
    name: String(raw.name ?? raw.title ?? raw.id ?? ""),
    kind: str(raw, "kind") ?? str(raw, "type") ?? kindHint,
    language: str(raw, "language"),
    sizeBytes: numOrNull(raw, "size_bytes") ?? (numOrNull(raw, "size_mb") != null ? numOrNull(raw, "size_mb")! * 1_048_576 : null),
    cached: boolOrNull(raw, "cached"),
    license,
    nonCommercial: boolOrNull(raw, "non_commercial") ?? isNonCommercial(license),
    description: str(raw, "description") ?? str(raw, "use"),
  }
}

export function normalizeResources(raw: unknown): WakewordResources {
  const r = isRecord(raw) ? raw : {}
  const piper = pick(r, "piper")
  const voicesRaw = isRecord(piper) ? piper.voices : (pick(r, "piper_voices") ?? r.voices ?? piper)
  const libritts = pick(r, "libritts")
  const lib = isRecord(libritts) ? libritts : {}
  const library: WakewordLibraryItem[] = []
  for (const key of ["negatives", "noise", "library", "datasets"]) {
    const value = r[key]
    if (Array.isArray(value)) library.push(...records(value).map((item) => libraryItem(item, key === "noise" ? "noise" : null)))
    else if (isRecord(value)) {
      // {negatives: {speech: {...}, noise: [...]}}
      for (const [k, v] of Object.entries(value)) {
        if (Array.isArray(v)) library.push(...records(v).map((item) => libraryItem(item, k)))
        else if (isRecord(v)) library.push(libraryItem({ id: k, name: k, ...v }, null))
      }
    }
  }
  return {
    languages: list(r.languages).map(String),
    piperVoices: list(voicesRaw).map((v) => {
      if (typeof v === "string") return { id: v, name: v, quality: null, speakers: null, license: null }
      const x = isRecord(v) ? v : {}
      return {
        id: String(x.id ?? x.name ?? ""),
        name: String(x.name ?? x.id ?? ""),
        quality: str(x, "quality"),
        speakers: numOrNull(x, "speakers") ?? numOrNull(x, "num_speakers"),
        license: str(x, "license"),
      }
    }),
    libritts: {
      available: isRecord(libritts) ? (boolOrNull(lib, "available") ?? boolOrNull(lib, "enabled") ?? true) : libritts !== false && libritts != null,
      license: str(lib, "license"),
      note: str(lib, "note") ?? str(lib, "notes"),
    },
    cloneEngines: list(pick(r, "clone_engines") ?? r.engines).map((e) => {
      if (typeof e === "string") return { modelId: e, name: e, loaded: null }
      const x = isRecord(e) ? e : {}
      const id = String(x.model_id ?? x.modelId ?? x.id ?? x.name ?? "")
      return { modelId: id, name: String(x.name ?? x.display_name ?? id), loaded: boolOrNull(x, "loaded") }
    }),
    corpora: records(r.corpora).map((x) => ({
      id: String(x.id ?? x.key ?? x.name ?? ""),
      name: String(x.name ?? x.id ?? ""),
      accent: str(x, "accent"),
      language: str(x, "language"),
      speakers: numOrNull(x, "speakers") ?? numOrNull(x, "num_speakers"),
      license: str(x, "license"),
      sizeBytes: numOrNull(x, "size_bytes"),
      cached: boolOrNull(x, "cached"),
    })),
    library,
  }
}

export function normalizeSampleSet(raw: unknown): WakewordSampleSet {
  const r = isRecord(raw) ? raw : {}
  return {
    id: String(r.id ?? ""),
    name: String(r.name ?? ""),
    // Los tres tipos; antes todo lo que no era «ambient» pasaba por «positive» y
    // los conjuntos de frases parecidas se tomaban por tomas de la palabra (09/12).
    kind: (["ambient", "near_miss"].includes(str(r, "kind") ?? "") ? str(r, "kind") : "positive") as WakewordSampleKind,
    language: str(r, "language"),
    phrase: str(r, "phrase"),
    sampleCount: numOrNull(r, "sample_count") ?? 0,
    totalSeconds: numOrNull(r, "total_seconds") ?? 0,
    speakers: list(pick(r, "speakers")).map(String),
    createdAt: str(r, "created_at"),
  }
}

export function normalizeSampleFile(raw: unknown): WakewordSampleFile {
  if (typeof raw === "string") return { name: raw, size: null, seconds: null, speaker: null, createdAt: null }
  const r = isRecord(raw) ? raw : {}
  return {
    name: String(r.name ?? r.filename ?? ""),
    size: numOrNull(r, "size") ?? numOrNull(r, "size_bytes"),
    seconds: numOrNull(r, "seconds") ?? numOrNull(r, "duration"),
    speaker: str(r, "speaker"),
    createdAt: str(r, "created_at"),
  }
}

export function normalizePreview(raw: unknown): WakewordPreviewClip[] {
  const clips = unwrap(raw, "clips")
  return clips.flatMap((c, i) => {
    const x: AnyRecord = typeof c === "string" ? { audio_b64: c } : isRecord(c) ? c : {}
    const label = String(x.label ?? x.voice ?? x.speaker ?? x.name ?? `#${i + 1}`)
    const url = str(x, "url")
    if (url) return [{ src: url, label }]
    const b64 = x.audio_b64 ?? x.wav_b64 ?? x.audioB64 ?? x.b64 ?? x.audio ?? x.data
    if (typeof b64 !== "string" || !b64) {
      const error = str(x, "error")
      return error ? [{ src: "", label, error }] : []
    }
    const src = b64.startsWith("data:") ? b64 : `data:${String(x.mime ?? "audio/wav")};base64,${b64}`
    return [{ src, label }]
  })
}

export function normalizeUploadResult(raw: unknown): WakewordUploadResult {
  const r = isRecord(raw) ? raw : {}
  return {
    added: list(r.added).map(normalizeSampleFile),
    rejected: records(r.rejected).map((x) => ({ name: String(x.name ?? ""), reason: String(x.reason ?? x.error ?? "") })),
  }
}

export function normalizeEstimate(raw: unknown): WakewordEstimate {
  const r = isRecord(raw) ? raw : {}
  const stages = records(r.stages)
    .map((x) => ({ stage: String(x.stage ?? x.id ?? x.name ?? ""), seconds: Number(x.seconds ?? x.s ?? NaN) }))
    .filter((x) => x.stage && Number.isFinite(x.seconds))
  const total = numOrNull(r, "total_seconds") ?? (stages.length ? stages.reduce((a, x) => a + x.seconds, 0) : null)
  const basis = pick(r, "basis")
  return {
    stages,
    totalSeconds: total,
    basis: basis == null ? null : typeof basis === "string" ? basis : isRecord(basis) ? String(basis.source ?? basis.kind ?? JSON.stringify(basis)) : String(basis),
  }
}

export function normalizeTestResult(raw: unknown): WakewordTestResult {
  const r = isRecord(raw) ? raw : {}
  const probabilities = list(r.probabilities)
    .map((p): [number, number] | null => {
      if (Array.isArray(p) && p.length >= 2) return [Number(p[0]), Number(p[1])]
      if (isRecord(p)) return [Number(p.t ?? p.time ?? p.t_s), Number(p.p ?? p.probability)]
      return null
    })
    .filter((p): p is [number, number] => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1]))
  return {
    probabilities,
    detections: list(r.detections).map(Number).filter(Number.isFinite),
    cutoff: numOrNull(r, "cutoff") ?? numOrNull(r, "probability_cutoff"),
    window: numOrNull(r, "window") ?? numOrNull(r, "sliding_window_size"),
  }
}

async function upload<T>(path: string, form: FormData): Promise<T> {
  const res = await httpFetch(path, { method: "POST", body: form })
  if (!res.ok) await raiseForStatus(res)
  return res.json() as Promise<T>
}

export function normalizeBoard(raw: unknown): WakewordBoard {
  const r = isRecord(raw) ? raw : {}
  return {
    id: str(r, "id") ?? "",
    label: str(r, "label") ?? str(r, "id") ?? "",
    chip: str(r, "chip") ?? "",
    pins: r.pins === true,
    available: r.available === true,
    version: str(r, "version"),
    tested: r.tested === true,
    signals: str(r, "signals"),
    customFirmware: r.custom_firmware === true,
    defaults: isRecord(r.defaults)
      ? {
          ws: numOrNull(r.defaults, "ws") ?? 0,
          sck: numOrNull(r.defaults, "sck") ?? 0,
          sd: numOrNull(r.defaults, "sd") ?? 0,
          channel: str(r.defaults, "channel") === "right" ? "right" : "left",
          ledType: (["none", "rgb", "gpio"].includes(str(r.defaults, "led_type") ?? "") ? str(r.defaults, "led_type") : "none") as WakewordBoardPins["ledType"],
          ledPin: numOrNull(r.defaults, "led_pin"),
        }
      : null,
  }
}

export function normalizeDevice(raw: unknown): WakewordDevice {
  const r = isRecord(raw) ? raw : {}
  return {
    id: str(r, "id") ?? "",
    name: str(r, "name") ?? "",
    board: str(r, "board") ?? "",
    boardLabel: str(r, "board_label") ?? str(r, "board") ?? "",
    customFirmware: r.custom_firmware === true,
    mac: str(r, "mac"),
    firmware: str(r, "firmware"),
    lastSeenAt: str(r, "last_seen_at"),
    online: r.online === true,
    monitor: r.monitor === true,
    recording: r.recording === true,
    levelDbfs: numOrNull(r, "level_dbfs"),
    buttonAt: numOrNull(r, "button_at"),
    gain: isRecord(r.gain) ? normalizeGain(r.gain) : null,
  }
}

export function normalizeGain(raw: unknown): WakewordDeviceGain {
  const r = isRecord(raw) ? raw : {}
  return { db: numOrNull(r, "db"), dbMin: numOrNull(r, "db_min"), dbMax: numOrNull(r, "db_max"), factor: numOrNull(r, "factor") ?? 1 }
}

export function normalizeLevels(raw: unknown): WakewordLevels {
  const r = isRecord(raw) ? raw : {}
  return {
    seconds: numOrNull(r, "seconds") ?? 0,
    loudestDbfs: numOrNull(r, "loudest_dbfs"),
    floorDbfs: numOrNull(r, "floor_dbfs"),
    peakDbfs: numOrNull(r, "peak_dbfs"),
    clipping: numOrNull(r, "clipping") ?? 0,
  }
}

function levelsBody(lv: WakewordLevels | null) {
  return lv
    ? { seconds: lv.seconds, loudest_dbfs: lv.loudestDbfs, floor_dbfs: lv.floorDbfs, peak_dbfs: lv.peakDbfs, clipping: lv.clipping }
    : null
}

export const wakewordApi = {
  resources: (language?: string) =>
    request<unknown>("GET", `${BASE_PATH}/resources${language ? `?language=${enc(language)}` : ""}`).then(normalizeResources),
  preview: (data: WakewordPreviewRequest) =>
    request<unknown>("POST", `${BASE_PATH}/preview`, data).then(normalizePreview),
  sampleSets: {
    list: () => request<unknown>("GET", `${BASE_PATH}/sample-sets`).then((r) => unwrap(r, "sample_sets").map(normalizeSampleSet)),
    get: (id: string) => request<unknown>("GET", `${BASE_PATH}/sample-sets/${enc(id)}`).then(normalizeSampleSet),
    create: (data: { name: string; kind: WakewordSampleKind; language: string; phrase?: string | null }) =>
      request<unknown>("POST", `${BASE_PATH}/sample-sets`, data).then(normalizeSampleSet),
    rename: (id: string, name: string) =>
      request<unknown>("PATCH", `${BASE_PATH}/sample-sets/${enc(id)}`, { name }).then(normalizeSampleSet),
    remove: (id: string) => request<void>("DELETE", `${BASE_PATH}/sample-sets/${enc(id)}`),
    files: (id: string) =>
      request<unknown>("GET", `${BASE_PATH}/sample-sets/${enc(id)}/files`).then((r) => unwrap(r, "files").map(normalizeSampleFile)),
    /** Sube ficheros sueltos o un ZIP; también cada toma del grabador. */
    upload: (id: string, files: (File | Blob)[], speaker?: string | null, filename?: string) => {
      const form = new FormData()
      for (const file of files) {
        const name = file instanceof File ? file.name : (filename ?? `toma-${Date.now()}.webm`)
        form.append("file", file, name)
      }
      if (speaker) form.append("speaker", speaker)
      return upload<unknown>(`${BASE_PATH}/sample-sets/${enc(id)}/files`, form).then(normalizeUploadResult)
    },
    fileUrl: (id: string, name: string) => remotePath(`${BASE_PATH}/sample-sets/${enc(id)}/files/${enc(name)}`),
    removeFile: (id: string, name: string) =>
      request<void>("DELETE", `${BASE_PATH}/sample-sets/${enc(id)}/files/${enc(name)}`),
  },
  jobs: {
    list: () => request<unknown>("GET", `${BASE_PATH}/jobs`).then((r) => unwrap(r, "jobs").map(normalizeJob)),
    get: (id: string) => request<unknown>("GET", `${BASE_PATH}/jobs/${enc(id)}`).then(normalizeJob),
    create: (data: WakewordJobCreate) => request<unknown>("POST", `${BASE_PATH}/jobs`, data).then(normalizeJob),
    rename: (id: string, name: string) =>
      request<unknown>("PATCH", `${BASE_PATH}/jobs/${enc(id)}`, { name }).then(normalizeJob),
    cancel: (id: string) => request<unknown>("POST", `${BASE_PATH}/jobs/${enc(id)}/cancel`).then(normalizeJob),
    remove: (id: string) => request<void>("DELETE", `${BASE_PATH}/jobs/${enc(id)}`),
    log: (id: string, tail = 300) =>
      request<unknown>("GET", `${BASE_PATH}/jobs/${enc(id)}/log?tail=${tail}`).then((r) =>
        Array.isArray(r) ? r.map(String) : isRecord(r) ? list(r.lines).map(String) : [],
      ),
    /** Trabajo nuevo a partir de otro, con los cambios que se pasen. */
    iterate: (id: string, data: { config?: Partial<WakewordConfig>; name?: string | null; gpu?: number | null } = {}) =>
      request<unknown>("POST", `${BASE_PATH}/jobs/${enc(id)}/iterate`, data).then(normalizeJob),
    downloadUrl: (id: string, kind: "tflite" | "json" | "zip") =>
      remotePath(`${BASE_PATH}/jobs/${enc(id)}/download/${kind}`),
    /** Clip del trabajo (``file`` = ``"<carpeta>/<nombre>"``, como en ``examples``); la cookie de sesión autentica el <audio>. */
    sampleUrl: (id: string, file: string) => {
      const [folder, name] = file.split("/", 2)
      return remotePath(`${BASE_PATH}/jobs/${enc(id)}/samples/${enc(folder)}/${enc(name ?? "")}`)
    },
    /** Guarda el umbral en el manifiesto servido (ESPHome lo lee de la URL). */
    setCutoff: (id: string, data: { probability_cutoff: number; sliding_window_size?: number | null }) =>
      request<unknown>("PATCH", `${BASE_PATH}/jobs/${enc(id)}/cutoff`, data).then(normalizeJob),
    /** Pasa una grabación (≤15 s) por el modelo entrenado. */
    test: (id: string, file: Blob, filename = `prueba-${Date.now()}.webm`) => {
      const form = new FormData()
      form.append("file", file, filename)
      return upload<unknown>(`${BASE_PATH}/jobs/${enc(id)}/test`, form).then(normalizeTestResult)
    },
  },
  /** Placas ESP grabadoras: graban tomas con su propio micrófono. */
  devices: {
    boards: () => request<unknown[]>("GET", `${BASE_PATH}/devices/boards`).then((r) => (Array.isArray(r) ? r.map(normalizeBoard) : [])),
    list: () => request<unknown[]>("GET", `${BASE_PATH}/devices`).then((r) => (Array.isArray(r) ? r.map(normalizeDevice) : [])),
    get: (id: string) => request<unknown>("GET", `${BASE_PATH}/devices/${enc(id)}`).then(normalizeDevice),
    create: (data: { name: string; board: string }) => request<unknown>("POST", `${BASE_PATH}/devices`, data).then(normalizeDevice),
    rename: (id: string, name: string) => request<unknown>("PATCH", `${BASE_PATH}/devices/${enc(id)}`, { name }).then(normalizeDevice),
    remove: (id: string) => request<void>("DELETE", `${BASE_PATH}/devices/${enc(id)}`),
    monitor: (id: string, on: boolean) => request<unknown>("POST", `${BASE_PATH}/devices/${enc(id)}/monitor`, { on }).then(normalizeDevice),
    /** Graba ``ms`` con el micrófono de la placa y devuelve el WAV (no se guarda). */
    capture: async (id: string, ms: number, countdown = 0): Promise<Blob> => {
      const res = await httpFetch(`${BASE_PATH}/devices/${enc(id)}/capture`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ms, countdown }),
      })
      if (!res.ok) await raiseForStatus(res)
      return res.blob()
    },
    /** Ganancia del micrófono: analógica (dB) y/o digital (×); la placa la guarda. */
    setGain: (id: string, data: { db?: number; factor?: number }) =>
      request<unknown>("POST", `${BASE_PATH}/devices/${enc(id)}/gain`, data).then(normalizeGain),
    /** Graba ``ms`` y devuelve solo los niveles. */
    measure: (id: string, ms: number) => request<unknown>("POST", `${BASE_PATH}/devices/${enc(id)}/measure`, { ms }).then(normalizeLevels),
    advice: (id: string, data: { noise: WakewordLevels | null; near: WakewordLevels | null; far: WakewordLevels | null }) =>
      request<unknown>("POST", `${BASE_PATH}/devices/${enc(id)}/advice`, {
        noise: levelsBody(data.noise),
        near: levelsBody(data.near),
        far: levelsBody(data.far),
      }).then((r): WakewordGainAdvice => {
        const x = isRecord(r) ? r : {}
        return {
          status: (str(x, "status") ?? "incomplete") as WakewordGainAdvice["status"],
          message: str(x, "message") ?? "",
          suggestDb: numOrNull(x, "suggest_db"),
          suggestFactor: numOrNull(x, "suggest_factor"),
          snrDb: numOrNull(x, "snr_db"),
        }
      }),
    /** SSE de la prueba en directo: la placa escucha y oCabra pasa su audio por el modelo. */
    listenUrl: (id: string, jobId: string, seconds = 120) =>
      sseUrl(`${BASE_PATH}/devices/${enc(id)}/listen?job_id=${enc(jobId)}&seconds=${seconds}`),
    /** Imagen de fábrica del firmware y dónde va la partición NVS. */
    firmware: async (board: string): Promise<{ image: Uint8Array; nvsOffset: number; version: string }> => {
      const res = await httpFetch(`${BASE_PATH}/devices/firmware/${enc(board)}`)
      if (!res.ok) await raiseForStatus(res)
      return {
        image: new Uint8Array(await res.arrayBuffer()),
        nvsOffset: Number(res.headers.get("X-Nvs-Offset") ?? 0),
        version: res.headers.get("X-Firmware-Version") ?? "",
      }
    },
    /** URL del WebSocket y token nuevo para un firmware propio (el anterior deja de valer). */
    token: (id: string) =>
      request<unknown>("POST", `${BASE_PATH}/devices/${enc(id)}/token`).then((r) => {
        const x = isRecord(r) ? r : {}
        return { url: str(x, "url") ?? "", token: str(x, "token") ?? "" }
      }),
    /** Partición NVS con el WiFi y un token nuevo (el anterior deja de valer). */
    install: async (
      id: string,
      data: { ssid: string; password: string; pins?: WakewordBoardPins | null },
    ): Promise<{ image: Uint8Array; nvsOffset: number }> => {
      const pins = data.pins
        ? { ws: data.pins.ws, sck: data.pins.sck, sd: data.pins.sd, channel: data.pins.channel, led_type: data.pins.ledType, led_pin: data.pins.ledPin }
        : null
      const res = await httpFetch(`${BASE_PATH}/devices/${enc(id)}/install`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ssid: data.ssid, password: data.password, pins }),
      })
      if (!res.ok) await raiseForStatus(res)
      return { image: new Uint8Array(await res.arrayBuffer()), nvsOffset: Number(res.headers.get("X-Nvs-Offset") ?? 0) }
    },
  },
  /** Casi palabras sugeridas por un LLM de oCabra (con las credenciales de quien pregunta). */
  nearMisses: (data: { phrase: string; language: string }) =>
    request<unknown>("POST", `${BASE_PATH}/near-misses`, data).then((r) =>
      unwrap(r, "suggestions").map(String).map((x) => x.trim()).filter(Boolean),
    ),
  /** Tiempo estimado por etapa con los ritmos medidos en esa GPU. */
  estimate: (data: { config: Partial<WakewordConfig>; gpu: number | null; language?: string }) =>
    request<unknown>("POST", `${BASE_PATH}/estimate`, data).then(normalizeEstimate),
}
