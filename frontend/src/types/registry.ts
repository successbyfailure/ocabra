// Tipos del dominio «registry» (REF-15).
// Extraídos de types/index.ts; el barrel index.ts los reexporta con export *.

import type { BackendExtraConfig, BackendType, CompatibleBackend, LoadPolicy } from "./models"

export interface DownloadJob {
  jobId: string;
  source: "huggingface" | "ollama" | "bitnet";
  modelRef: string;
  artifact?: string | null;
  registerConfig?: {
    displayName?: string;
    loadPolicy?: LoadPolicy;
    /** Explicit backend choice; omit to let the server infer one. */
    backendType?: BackendType;
    pinPermanent?: boolean;
    preferredGpu?: number | null;
    extraConfig?: BackendExtraConfig;
    /** Public name of the model (`gemma4:e4b`, `qwen3-8b-q4_k_m`). */
    modelKey?: string;
    /** llama.cpp only: devices the model may use. After the download the
     *  server plans its presets from llama.cpp's memory projection. */
    placement?: { gpus: number[]; cpu: boolean };
    /** Deployment that serves the public name. */
    defaultBackend?: BackendType;
    /** Every deployment to create from the same file (default included). */
    backends?: BackendType[];
  } | null;
  status: "queued" | "downloading" | "completed" | "failed" | "cancelled";
  progressPct: number;
  speedMbS: number | null;
  etaSeconds: number | null;
  error: string | null;
  startedAt: string;
  completedAt: string | null;
  kind: "install" | "update";
  /** Notes from the automatic preconfiguration after the download (it needs
   *  RAM, it did not fit, the memory projection was unavailable…). */
  setupWarnings?: string[];
}

/** What this server can give one new model, per GPU and in RAM
 *  (GET /ocabra/registry/placement-budget): the same budget the planner
 *  uses after the download, so the install dialog judges fit the same way. */
export interface PlacementBudget {
  gpus: { index: number; name: string; totalMb: number; budgetMb: number }[];
  ramTotalMb: number;
  ramAvailableMb: number;
}

export type DownloadSource = "huggingface" | "ollama" | "bitnet";

export interface HFVLLMRuntimeProbe {
  status:
    | "supported_native"
    | "supported_transformers_backend"
    | "supported_pooling"
    | "needs_remote_code"
    | "missing_chat_template"
    | "missing_tool_parser"
    | "missing_reasoning_parser"
    | "needs_hf_overrides"
    | "unsupported_tokenizer"
    | "unsupported_architecture"
    | "unavailable"
    | "unknown";
  reason: string | null;
  recommendedModelImpl: "auto" | "vllm" | "transformers" | null;
  recommendedRunner: "generate" | "pooling" | null;
  tokenizerLoad: boolean | null;
  configLoad: boolean | null;
  observedAt: string | null;
}

export interface HFVLLMSupport {
  classification:
    | "native_vllm"
    | "transformers_backend"
    | "pooling"
    | "unsupported"
    | "unknown";
  label: string;
  modelImpl: "auto" | "vllm" | "transformers" | null;
  runner: "generate" | "pooling" | null;
  taskMode:
    | "generate"
    | "multimodal_generate"
    | "pooling"
    | "multimodal_pooling"
    | null;
  requiredOverrides: string[];
  recipeId: string | null;
  recipeNotes: string[];
  recipeModelImpl: "auto" | "vllm" | "transformers" | null;
  recipeRunner: "generate" | "pooling" | null;
  suggestedConfig: Record<string, unknown>;
  suggestedTuning: Record<string, unknown>;
  runtimeProbe: HFVLLMRuntimeProbe | null;
}

export interface HFModelCard {
  repoId: string;
  modelName: string;
  task: string | null;
  downloads: number;
  likes: number;
  sizeGb: number | null;
  tags: string[];
  gated: boolean;
  suggestedBackend: BackendType;
  // Backends that this repo can run on (suggestedBackend always first).
  // Empty/missing array means just [suggestedBackend] is supported.
  backendOptions?: BackendType[];
  compatibility?: string;
  compatibilityReason?: string | null;
  vllmSupport?: HFVLLMSupport | null;
  compatibleBackends?: CompatibleBackend[];
  createdAt?: string | null;
  lastModified?: string | null;
  /** Parameters in billions, from the Hub's metadata. */
  parametersB?: number | null;
  /** Weight formats in the repo ("gguf", "safetensors"). */
  formats?: string[];
  contextLength?: number | null;
}

export interface HFModelVariant {
  variantId: string;
  label: string;
  artifact: string | null;
  sizeGb: number | null;
  format: string;
  quantization: string | null;
  backendType: BackendType;
  isDefault: boolean;
  installable?: boolean;
  compatibility?: string;
  compatibilityReason?: string | null;
  vllmSupport?: HFVLLMSupport | null;
  compatibleBackends?: CompatibleBackend[];
  /** Repo files the weights are made of (every part of a split GGUF). */
  files?: string[];
  /** Extra files to download with the artifact (e.g. a split's n-gram table). */
  companionFiles?: string[];
}

export interface OllamaModelCard {
  name: string;
  description: string;
  tags: string[];
  sizeGb: number | null;
  pulls: number;
  /** ollama.com badges: vision, tools, thinking, embedding, audio… */
  capabilities?: string[];
  /** Published parameter sizes ("8b", "30b", "e4b"). */
  sizes?: string[];
  compatibleBackends?: CompatibleBackend[];
}

export interface OllamaModelVariant {
  name: string;
  tag: string;
  sizeGb: number | null;
  parameterSize: string | null;
  quantization: string | null;
  contextWindow: string | null;
  modality: string | null;
  updatedHint: string | null;
  compatibleBackends?: CompatibleBackend[];
  /** From the manifest: weights alone, and the vision projector (loaded only
   *  for images by llama.cpp Makespace). `sizeGb` is both together. */
  modelSizeGb?: number | null;
  projectorSizeGb?: number | null;
}

export interface LocalModel {
  modelId: string;
  path: string;
  sizeGb: number;
  backendType: BackendType;
  configured: boolean;
  // Where the file was discovered. "ollama-shared" entries point at a GGUF
  // blob inside Ollama's content-addressed store and can be served by our
  // llama.cpp backend without re-downloading.
  source?: "huggingface" | "gguf" | "ollama" | "ollama-shared";
  /** Metadatos del tokenizer que trae el escaneo local (GGUF). Opcionales. */
  vocabSize?: number | null;
  bosId?: number | null;
  eosId?: number | null;
}

// ── «Get models» recommendations (backends#48) ─────────────────────────────

export type RecommendationVendor = "nvidia" | "amd" | "none"

export interface RecommendationHardware {
  vendor: RecommendationVendor
  gpus: { index: number; name: string; totalMb: number; budgetMb: number }[]
  ramTotalMb: number
  ramAvailableMb: number
  cpuCores: number | null
  diskFreeMb: number | null
}

export interface RecommendationRange {
  min: number
  max: number
}

/** The figure shown for a pair, and the machine it was measured on. */
export interface RecommendationExpected {
  generationTps: RecommendationRange
  promptTps: RecommendationRange | null
  context: number | null
  machine: string
  machineGpu: string
  /** "gpu": entirely on the GPU; "gpu+ram": split with the RAM. */
  placement: "gpu" | "gpu+ram"
  /** Measured on another kind of card than this server's. */
  otherHardware: boolean
  date: string
  notes: string | null
  source: string
}

export interface RecommendationBackendNeed {
  type: string
  flavor: string | null
  installed: boolean
  installedFlavor: string | null
  why?: string | null
}

export interface Recommendation {
  id: string
  title: string
  summary: string
  /** "huggingface" (repo + file) or "ollama" (a tag of the Ollama library). */
  source: "huggingface" | "ollama"
  repo: string
  artifact: string | null
  files: string[]
  sizeMb: number
  modelKey: string
  modelId: string
  backend: RecommendationBackendNeed
  alsoNeeds: RecommendationBackendNeed[]
  requirements: string
  fits: boolean
  reason: string
  warnings: string[]
  /** Null = not measured. */
  expected: RecommendationExpected | null
  /** Why there is no figure although the table has one (it was split with the
   *  RAM and the model fits entirely in this server's GPU). */
  expectedNote?: string | null
  registered: boolean
}

export interface RecommendationsResponse {
  reviewed: string
  hardware: RecommendationHardware
  recommendations: Recommendation[]
  excluded: Recommendation[]
}

export type RecommendationStepStatus = "pending" | "running" | "done" | "skipped" | "failed"

export interface RecommendationInstallStep {
  key: string
  label: string
  status: RecommendationStepStatus
  progress: number | null
  detail: string | null
  error: string | null
}

export interface RecommendationInstallRun {
  recommendationId: string
  modelId: string
  modelKey: string
  status: "running" | "done" | "failed"
  steps: RecommendationInstallStep[]
  download: {
    jobId: string
    status: string
    progressPct: number
    speedMbS: number | null
    etaSeconds: number | null
    error: string | null
  } | null
  warnings: string[]
  error: string | null
  startedAt: string
  finishedAt: string | null
}
