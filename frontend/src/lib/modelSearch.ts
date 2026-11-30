/**
 * Search and filters of «Get models»: what kind of model a Hugging Face or
 * Ollama result is, its size in parameters, how it fits this machine, and
 * the filters over all of that. Pure functions, so the page stays a view.
 */
import type {
  BackendType,
  CompatibleBackend,
  GPUState,
  HFModelCard,
  OllamaModelCard,
  PlacementBudget,
} from "@/types"
import { variantFit, type VariantFit } from "@/components/explore/DevicePlacementPicker"

export type ModelKind =
  | "llm"
  | "vision"
  | "embedding"
  | "rerank"
  | "image"
  | "video"
  | "stt"
  | "tts"
  | "other"

export const KIND_LABELS: Record<Exclude<ModelKind, "other">, string> = {
  llm: "LLM",
  vision: "Visión",
  embedding: "Embeddings",
  rerank: "Rerank",
  image: "Imagen",
  video: "Vídeo",
  stt: "Voz → texto",
  tts: "Texto → voz",
}

/** Hugging Face pipeline tags searched for each kind (one request each). */
export const HF_TASKS_BY_KIND: Record<Exclude<ModelKind, "other">, string[]> = {
  llm: ["text-generation"],
  vision: ["image-text-to-text"],
  embedding: ["feature-extraction", "sentence-similarity"],
  rerank: ["text-ranking", "text-classification"],
  image: ["text-to-image", "image-to-image"],
  video: ["text-to-video", "image-to-video"],
  stt: ["automatic-speech-recognition"],
  tts: ["text-to-speech", "text-to-audio"],
}

/** Kinds the Ollama library has (no rerank, image, video or speech models). */
export const OLLAMA_KINDS: ModelKind[] = ["llm", "vision", "embedding"]

const TASK_KIND: Record<string, ModelKind> = {
  "text-generation": "llm",
  "text2text-generation": "llm",
  conversational: "llm",
  "image-text-to-text": "vision",
  "visual-question-answering": "vision",
  "any-to-any": "vision",
  "feature-extraction": "embedding",
  "sentence-similarity": "embedding",
  "text-ranking": "rerank",
  "text-to-image": "image",
  "image-to-image": "image",
  "text-to-video": "video",
  "image-to-video": "video",
  "automatic-speech-recognition": "stt",
  "text-to-speech": "tts",
  "text-to-audio": "tts",
}

export function hfKind(card: Pick<HFModelCard, "task" | "repoId" | "tags" | "formats">): ModelKind {
  const name = card.repoId.toLowerCase()
  if (/rerank/.test(name)) return "rerank"
  const byTask = card.task ? TASK_KIND[card.task] : undefined
  if (byTask) return byTask
  if (card.task === "text-classification") return "other"
  if (/embed/.test(name)) return "embedding"
  if (/whisper|parakeet|asr/.test(name)) return "stt"
  const tags = new Set(card.tags.map((t) => t.toLowerCase()))
  if (tags.has("text-generation") || tags.has("conversational")) return "llm"
  if ((card.formats ?? []).includes("gguf") || tags.has("gguf")) return "llm"
  return "other"
}

export function ollamaKind(card: Pick<OllamaModelCard, "capabilities" | "name">): ModelKind {
  const caps = new Set((card.capabilities ?? []).map((c) => c.toLowerCase()))
  if (caps.has("embedding") || /embed/.test(card.name)) return "embedding"
  if (caps.has("vision")) return "vision"
  return "llm"
}

/** Does a result of kind ``kind`` belong under the ``filter`` chip? Vision
 *  models are LLMs too. */
export function kindMatches(kind: ModelKind, filter: ModelKind | ""): boolean {
  if (!filter) return true
  if (filter === "llm") return kind === "llm" || kind === "vision"
  return kind === filter
}

/** "8b" → 8, "270m" → 0.27, "e4b" → 4, "8x7b" → 56; null if not a size. */
export function parseParamSize(label: string): number | null {
  const s = label.trim().toLowerCase()
  const moe = /^(\d+)x(\d+(?:\.\d+)?)b$/.exec(s)
  if (moe) return Number(moe[1]) * Number(moe[2])
  const m = /^e?(\d+(?:\.\d+)?)([mbt])$/.exec(s)
  if (!m) return null
  const n = Number(m[1])
  return m[2] === "m" ? n / 1000 : m[2] === "t" ? n * 1000 : n
}

export type SizeFilter = "" | "tiny" | "small" | "medium" | "large"

export const SIZE_LABELS: Record<Exclude<SizeFilter, "">, string> = {
  tiny: "< 2B",
  small: "2 – 10B",
  medium: "10 – 40B",
  large: "> 40B",
}

export function sizeMatches(paramsB: number | null | undefined, filter: SizeFilter): boolean {
  if (!filter) return true
  if (paramsB == null) return false // unknown is not «small»
  if (filter === "tiny") return paramsB < 2
  if (filter === "small") return paramsB >= 2 && paramsB <= 10
  if (filter === "medium") return paramsB > 10 && paramsB <= 40
  return paramsB > 40
}

/** GB of a Q4_K_M GGUF of ``paramsB`` billions (what an Ollama tag weighs). */
export function q4SizeGb(paramsB: number): number {
  return (paramsB * 1e9 * (4.85 / 8)) / 1024 ** 3
}

export type FitFilter = "" | "gpu" | "ram"

/** «gpu»: runs entirely on the GPUs (one, or split); «ram»: also with part in RAM. */
export function fitMatches(fit: VariantFit, filter: FitFilter): boolean {
  if (!filter) return true
  if (filter === "gpu") return fit === "gpu" || fit === "split"
  return fit === "gpu" || fit === "split" || fit === "ram"
}

/** One search result, either source, with what the filters need. */
export interface SearchResult {
  key: string
  source: "huggingface" | "ollama"
  kind: ModelKind
  /** Parameter sizes in billions (several for an Ollama family). */
  paramsB: number[]
  formats: string[]
  compatibleBackends: CompatibleBackend[]
  gated: boolean
  /** Best fit of any size of this result on this machine. */
  fit: VariantFit
  /** Largest Ollama size that still runs entirely on GPU, e.g. "30b". */
  largestOnGpu?: string | null
  hf?: HFModelCard
  ollama?: OllamaModelCard
}

type GpuLike = Pick<GPUState, "index" | "name" | "totalVramMb">

const FIT_RANK: Record<VariantFit, number> = { gpu: 4, split: 3, ram: 2, too_big: 1, unknown: 0 }

export function fromHF(card: HFModelCard, gpus: GpuLike[], budget?: PlacementBudget | null): SearchResult {
  const paramsB = card.parametersB ? [card.parametersB] : []
  return {
    key: `hf:${card.repoId}`,
    source: "huggingface",
    kind: hfKind(card),
    paramsB,
    formats: card.formats ?? [],
    compatibleBackends: card.compatibleBackends ?? [],
    gated: card.gated,
    fit: variantFit(card.sizeGb, gpus, budget),
    hf: card,
  }
}

export function fromOllama(card: OllamaModelCard, gpus: GpuLike[], budget?: PlacementBudget | null): SearchResult {
  const sized = (card.sizes ?? [])
    .map((label) => ({ label, b: parseParamSize(label) }))
    .filter((s): s is { label: string; b: number } => s.b != null)
  let fit: VariantFit = sized.length ? "too_big" : "unknown"
  let largestOnGpu: string | null = null
  for (const s of sized) {
    const f = variantFit(q4SizeGb(s.b), gpus, budget)
    if (FIT_RANK[f] > FIT_RANK[fit]) fit = f
    if (f === "gpu" && (largestOnGpu == null || s.b > (parseParamSize(largestOnGpu) ?? 0))) {
      largestOnGpu = s.label
    }
  }
  return {
    key: `ollama:${card.name}`,
    source: "ollama",
    kind: ollamaKind(card),
    paramsB: sized.map((s) => s.b),
    formats: ["gguf"],
    compatibleBackends: card.compatibleBackends ?? [],
    gated: false,
    fit,
    largestOnGpu,
    ollama: card,
  }
}

export interface SearchFilterState {
  kind: ModelKind | ""
  size: SizeFilter
  fit: FitFilter
  format: "" | "gguf" | "safetensors"
  /** A backend type, "installed" (any installed backend) or "" (any). */
  backend: BackendType | "installed" | ""
  hideGated: boolean
}

export const EMPTY_FILTERS: SearchFilterState = {
  kind: "",
  size: "",
  fit: "",
  format: "",
  backend: "",
  hideGated: false,
}

export function applyFilters(results: SearchResult[], f: SearchFilterState): SearchResult[] {
  return results.filter((r) => {
    if (!kindMatches(r.kind, f.kind)) return false
    if (f.size && !r.paramsB.some((b) => sizeMatches(b, f.size))) return false
    if (f.fit && !fitMatches(r.fit, f.fit)) return false
    if (f.format && !r.formats.includes(f.format)) return false
    if (f.backend === "installed" && !r.compatibleBackends.some((c) => c.installed)) return false
    if (f.backend && f.backend !== "installed" && !r.compatibleBackends.some((c) => c.backend === f.backend)) {
      return false
    }
    if (f.hideGated && r.gated) return false
    return true
  })
}

/** Backends offered by the backend filter: those the results can use. */
export function backendsIn(results: SearchResult[]): BackendType[] {
  const seen = new Set<BackendType>()
  for (const r of results) for (const c of r.compatibleBackends) seen.add(c.backend)
  return [...seen].sort()
}
