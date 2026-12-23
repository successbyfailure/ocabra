import { useEffect, useMemo, useRef, useState } from "react"
import { Link } from "react-router"
import * as Dialog from "@radix-ui/react-dialog"
import { ChevronDown, ChevronRight, Search, X } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import {
  DevicePlacementPicker,
  VARIANT_FIT_LABEL,
  assessPlacement,
  pickBestVariant,
  variantFit,
} from "@/components/explore/DevicePlacementPicker"
import { ModelResultCard } from "@/components/explore/ModelResultCard"
import { RecommendationsSection } from "@/components/explore/RecommendationsSection"
import { BackendIcons, backendLabel, compatibleToItems } from "@/components/models/BackendIcons"
import {
  EMPTY_FILTERS,
  HF_TASKS_BY_KIND,
  KIND_LABELS,
  OLLAMA_KINDS,
  SIZE_LABELS,
  applyFilters,
  backendsIn,
  fromHF,
  fromOllama,
  type FitFilter,
  type ModelKind,
  type SearchFilterState,
  type SearchResult,
  type SizeFilter,
} from "@/lib/modelSearch"
import { getProbeOverrideHint, getProbeStatusLabel } from "@/lib/vllmProbe"
import { useDownloadStore } from "@/stores/downloadStore"
import { useGpuStore } from "@/stores/gpuStore"
import type {
  BackendType,
  CompatibleBackend,
  DownloadSource,
  HFModelCard as HFCardType,
  HFModelVariant,
  LoadPolicy,
  OllamaModelCard as OllamaCardType,
  OllamaModelVariant,
  PlacementBudget,
  VLLMConfig,
} from "@/types"

interface InstallTarget {
  source: DownloadSource
  modelRef: string
  title: string
  ollamaBase?: string
  // Backends the repo can be served with, when more than one applies (e.g.
  // safetensors + GGUF in one upload, or upstream llama.cpp vs the Makespace
  // fork). The registration used to always re-infer a single backend and
  // ignore the choice; it now honours `backend_type` in register_config.
  backendOptions?: BackendType[]
  // Card-level compatibility (fallback when the variant carries none).
  compatibleBackends?: CompatibleBackend[]
}

const LLAMACPP_PREFERRED: BackendType = "llamacpp_mks"

/**
 * Text of a Hugging Face variant in the picker. The file name goes in: a repo
 * can have several builds with the same quantization label (two «Q8_0» from
 * different folders), and without it there was no telling them apart.
 */
export function hfVariantOptionText(variant: HFModelVariant): string {
  const parts = [variant.label]
  const fileName = variant.artifact?.split("/").pop()
  if (fileName && !variant.label.includes(fileName)) parts.push(fileName)
  if (variant.sizeGb) parts.push(`${variant.sizeGb.toFixed(1)} GB`)
  if (variant.quantization && !variant.label.includes(variant.quantization)) {
    parts.push(variant.quantization)
  }
  if (variant.backendType) parts.push(variant.backendType)
  return parts.join(" · ")
}

function isGgufVariant(variant: HFModelVariant | null | undefined): boolean {
  if (!variant) return false
  return variant.format?.toLowerCase() === "gguf" || Boolean(variant.artifact?.toLowerCase().endsWith(".gguf"))
}

/**
 * Public name proposed for a download. Ollama: the tag itself
 * (`gemma4:e4b`). HuggingFace/BitNet: repo name without the org, lowercased,
 * plus `-<quant>` for a GGUF variant (`qwen3-8b-q4_k_m`); a trailing `-gguf`
 * in the repo name is dropped in that case so it does not read twice.
 */
export function suggestModelKey(
  source: DownloadSource,
  ref: string,
  variant?: HFModelVariant | null,
): string {
  if (source === "ollama") return ref.trim()
  const repoName = (ref.split("/").pop() ?? ref).trim().toLowerCase()
  const quant = variant?.quantization?.trim().toLowerCase()
  if (isGgufVariant(variant) && quant) {
    const base = repoName.replace(/[-_.]gguf$/, "")
    return base.endsWith(`-${quant}`) ? base : `${base}-${quant}`
  }
  return repoName
}

/**
 * Default backend preselected in the install dialog: the production
 * llama.cpp for GGUF/Ollama when installed, else the variant's own backend,
 * else the first installed compatible one.
 */
export function pickDefaultBackend(
  compatible: CompatibleBackend[],
  opts: { gguf: boolean; variantBackend?: BackendType | null },
): BackendType | "" {
  const installed = compatible.filter((entry) => entry.installed)
  if (opts.gguf && installed.some((entry) => entry.backend === LLAMACPP_PREFERRED)) {
    return LLAMACPP_PREFERRED
  }
  if (opts.variantBackend && installed.some((entry) => entry.backend === opts.variantBackend)) {
    return opts.variantBackend
  }
  return installed[0]?.backend ?? ""
}

function AdvancedDetails({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="space-y-2">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        Detalles avanzados
      </button>
      {open && <div className="space-y-2">{children}</div>}
    </div>
  )
}

export function getProbePreconfigurationNotice(variant: HFModelVariant | null): string | null {
  const support = variant?.vllmSupport
  const probe = support?.runtimeProbe
  if (!support || !probe) return null
  if (!probe.recommendedModelImpl && !probe.recommendedRunner) return null

  return [
    "La preconfiguracion automatica usara la recomendacion verificada por probe",
    probe.recommendedModelImpl ? `model_impl=${probe.recommendedModelImpl}` : null,
    probe.recommendedRunner ? `runner=${probe.recommendedRunner}` : null,
  ]
    .filter(Boolean)
    .join(" · ")
}

export function getRecipeProbeDifferenceNotice(variant: HFModelVariant | null): string | null {
  const support = variant?.vllmSupport
  const probe = support?.runtimeProbe
  if (!support || !probe) return null

  const recipeModelImpl = support.recipeModelImpl
  const recipeRunner = support.recipeRunner
  const finalModelImpl = probe.recommendedModelImpl ?? support.modelImpl
  const finalRunner = probe.recommendedRunner ?? support.runner

  if (
    (!recipeModelImpl || recipeModelImpl === finalModelImpl) &&
    (!recipeRunner || recipeRunner === finalRunner)
  ) {
    return null
  }

  return [
    "La recomendacion final del probe difiere de la recipe base",
    recipeModelImpl ? `recipe model_impl=${recipeModelImpl}` : null,
    recipeRunner ? `recipe runner=${recipeRunner}` : null,
    finalModelImpl ? `final model_impl=${finalModelImpl}` : null,
    finalRunner ? `final runner=${finalRunner}` : null,
  ]
    .filter(Boolean)
    .join(" · ")
}

function toRecipeRegisterConfig(
  title: string,
  loadPolicy: LoadPolicy,
  variant: HFModelVariant | null,
  backendType?: BackendType | null,
) {
  const support = variant?.vllmSupport
  // camelCase here, like the rest of the frontend; api/client.ts maps the
  // payload to the snake_case keys the backend reads. It used to ship this
  // object verbatim, so every field was silently dropped — including the
  // whole vLLM recipe preconfiguration.
  const base = {
    displayName: title,
    loadPolicy,
    ...(backendType ? { backendType } : {}),
  }
  if (!support) {
    return base
  }

  const vllmConfig: VLLMConfig = {
    recipeId: support.recipeId,
    recipeNotes: support.recipeNotes,
    recipeModelImpl: support.recipeModelImpl,
    recipeRunner: support.recipeRunner,
    suggestedConfig: support.suggestedConfig,
    suggestedTuning: support.suggestedTuning,
    probeStatus: support.runtimeProbe?.status ?? null,
    probeReason: support.runtimeProbe?.reason ?? null,
    probeObservedAt: support.runtimeProbe?.observedAt ?? null,
    probeRecommendedModelImpl: support.runtimeProbe?.recommendedModelImpl ?? null,
    probeRecommendedRunner: support.runtimeProbe?.recommendedRunner ?? null,
    modelImpl: support.modelImpl,
    runner: support.runner,
  }

  for (const [key, value] of Object.entries(support.suggestedConfig)) {
    if (key === "tool_call_parser") vllmConfig.toolCallParser = String(value)
    if (key === "reasoning_parser") vllmConfig.reasoningParser = String(value)
    if (key === "chat_template") vllmConfig.chatTemplate = String(value)
    if (key === "hf_overrides") {
      vllmConfig.hfOverrides =
        typeof value === "string" || (typeof value === "object" && value !== null)
          ? (value as string | Record<string, unknown>)
          : null
    }
  }

  return {
    ...base,
    extraConfig: {
      vllm: vllmConfig,
    },
  }
}

type SourceFilter = "all" | "huggingface" | "ollama"

const LLAMA_FAMILY: BackendType[] = ["llamacpp_mks", "llama_cpp"]
const SUGGESTIONS = ["qwen3", "gemma", "llama", "mistral", "gpt-oss", "bge", "whisper", "flux"]

/** What an Ollama tag needs in memory to run: its weights (the manifest's
 *  model layer). The page's figure adds the vision projector, which llama.cpp
 *  (Makespace) loads only for images: Bonsai 9B read as 3.2 GB instead of
 *  2.4 and «did not fit» a 6 GB card (2026-11-30). */
function ollamaWeightsGb(variant: OllamaModelVariant | null | undefined): number | null {
  if (!variant) return null
  return variant.modelSizeGb ?? variant.sizeGb ?? null
}

/** Ollama tags that are a size of the family ("8b", "latest"), not one of its
 *  quantizations ("8b-q8_0", "8b-fp16"): what the dialog chooses among. */
function isPlainOllamaTag(tag: string): boolean {
  return !/-(q\d|iq\d|fp\d|bf16|f16|f32)/i.test(tag)
}

function HardwareStrip({
  gpus,
  budget,
}: {
  gpus: { index: number; name: string; totalVramMb: number }[]
  budget: PlacementBudget | null
}) {
  if (gpus.length === 0 && !budget) return null
  const gb = (mb: number) => `${(mb / 1024).toFixed(mb < 10240 ? 1 : 0)} GB`
  return (
    <div
      className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg border border-border bg-card/60 px-3 py-2 text-xs text-muted-foreground"
      data-testid="hardware-strip"
    >
      <span className="font-medium text-foreground">Este servidor</span>
      {gpus.map((g) => {
        const free = budget?.gpus.find((b) => b.index === g.index)?.budgetMb
        return (
          <span key={g.index}>
            GPU {g.index} · {g.name.replace(/^NVIDIA (GeForce )?/, "")} · {gb(g.totalVramMb)}
            {free != null && <span className="text-emerald-400"> ({gb(free)} para un modelo)</span>}
          </span>
        )
      })}
      {gpus.length === 0 && <span>Sin GPU: los modelos irán a la RAM (lento)</span>}
      {budget && budget.ramTotalMb > 0 && (
        <span>
          RAM · {gb(budget.ramTotalMb)}
          <span className="text-emerald-400"> ({gb(budget.ramAvailableMb)} libres)</span>
        </span>
      )}
    </div>
  )
}

function FilterSelect<T extends string>({
  label,
  value,
  onChange,
  options,
}: {
  label: string
  value: T
  onChange: (value: T) => void
  options: { value: T; label: string }[]
}) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted-foreground">
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(event) => onChange(event.target.value as T)}
        className="rounded-md border border-border bg-background px-2 py-1.5 text-sm text-foreground"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  )
}

export function GetModels() {
  const [query, setQuery] = useState("")
  const [debouncedQuery, setDebouncedQuery] = useState(query)
  const [source, setSource] = useState<SourceFilter>("all")
  const [filters, setFilters] = useState<SearchFilterState>(EMPTY_FILTERS)
  const [hfResults, setHfResults] = useState<HFCardType[]>([])
  const [ollamaResults, setOllamaResults] = useState<OllamaCardType[]>([])
  const [loading, setLoading] = useState(false)
  const [budget, setBudget] = useState<PlacementBudget | null>(null)
  const [installTarget, setInstallTarget] = useState<InstallTarget | null>(null)
  const [selectedBackendType, setSelectedBackendType] = useState<BackendType | "">("")
  const [ollamaVariants, setOllamaVariants] = useState<OllamaModelVariant[]>([])
  const [hfVariants, setHfVariants] = useState<HFModelVariant[]>([])
  const [selectedHFVariantId, setSelectedHFVariantId] = useState("")
  const [selectedVariant, setSelectedVariant] = useState("")
  const [variantLoading, setVariantLoading] = useState(false)
  const [loadPolicy, setLoadPolicy] = useState<LoadPolicy>("on_demand")
  // Devices for a llama.cpp deployment (null = every GPU). The server plans
  // the presets from llama.cpp's projection once the file is downloaded.
  const gpus = useGpuStore((state) => state.gpus)
  const [placeGpus, setPlaceGpus] = useState<number[] | null>(null)
  const [placeCpu, setPlaceCpu] = useState(false)
  // CPU ticked by the dialog itself (the model only fits with RAM), not by
  // the user: undone if a smaller variant is chosen; a user's click wins.
  const [cpuAuto, setCpuAuto] = useState(false)
  const [cpuTouched, setCpuTouched] = useState(false)
  const [modelKey, setModelKey] = useState("")
  const [deployBackends, setDeployBackends] = useState<BackendType[]>([])
  const [defaultBackend, setDefaultBackend] = useState<BackendType | "">("")

  // GPUs to judge fit with: the live store, or the budget's list before the
  // first GPU poll arrives.
  const fitGpus = useMemo(
    () =>
      gpus.length > 0
        ? gpus
        : (budget?.gpus ?? []).map((g) => ({ index: g.index, name: g.name, totalVramMb: g.totalMb })),
    [gpus, budget],
  )
  const fitRef = useRef({ gpus: fitGpus, budget })
  fitRef.current = { gpus: fitGpus, budget }

  useEffect(() => {
    let active = true
    const fetchBudget = api.registry.getPlacementBudget
    if (!fetchBudget) return
    void Promise.resolve(fetchBudget())
      .then((value) => {
        if (active && value) setBudget(value)
      })
      .catch(() => {
        // older server: fit is judged by total VRAM
      })
    return () => {
      active = false
    }
  }, [])

  const selectedHFVariant = installTarget?.source === "huggingface"
    ? hfVariants.find((v) => v.variantId === selectedHFVariantId) ?? null
    : null
  const probePreconfigurationNotice = getProbePreconfigurationNotice(selectedHFVariant)
  const recipeProbeDifferenceNotice = getRecipeProbeDifferenceNotice(selectedHFVariant)
  const probeStatusLabel = getProbeStatusLabel(selectedHFVariant?.vllmSupport?.runtimeProbe?.status)
  const probeOverrideHint = getProbeOverrideHint(selectedHFVariant?.vllmSupport?.runtimeProbe?.status)
  const selectedOllamaVariant = installTarget?.source === "ollama"
    ? ollamaVariants.find((v) => v.name === selectedVariant) ?? null
    : null
  const selectedFileVariant = selectedHFVariant
  // Backends that can serve the file about to be downloaded: the selected
  // variant's list when the server sent one, else the card's.
  const currentCompat: CompatibleBackend[] = useMemo(() => {
    const fromVariant =
      installTarget?.source === "ollama"
        ? selectedOllamaVariant?.compatibleBackends
        : selectedFileVariant?.compatibleBackends
    if (fromVariant && fromVariant.length > 0) return fromVariant
    return installTarget?.compatibleBackends ?? []
  }, [installTarget, selectedOllamaVariant, selectedFileVariant])
  const currentIsGguf = installTarget?.source === "ollama" || isGgufVariant(selectedFileVariant)
  const variantBackend = selectedFileVariant?.backendType ?? null
  const placementBackend =
    defaultBackend || variantBackend || (installTarget?.source === "ollama" ? "llamacpp_mks" : "")
  const placementApplies = placementBackend === "llamacpp_mks" || placementBackend === "llama_cpp"
  const selectedPlaceGpus = placeGpus ?? fitGpus.map((g) => g.index)
  const placementAssessment = assessPlacement(
    ollamaWeightsGb(selectedOllamaVariant) ?? selectedFileVariant?.sizeGb ?? null,
    fitGpus,
    selectedPlaceGpus,
    placeCpu,
    budget,
  )
  const llamaCompat = currentCompat.filter((entry) => LLAMA_FAMILY.includes(entry.backend))
  const needsLlamaInstall =
    currentIsGguf && llamaCompat.length > 0 && !llamaCompat.some((entry) => entry.installed)
  const noBackendInstalled =
    currentCompat.length > 0 && !currentCompat.some((entry) => entry.installed)

  useEffect(() => {
    setPlaceGpus(null)
    // Without GPUs the CPU is the only place it can run.
    setPlaceCpu(fitRef.current.gpus.length === 0)
    setCpuAuto(false)
    setCpuTouched(false)
  }, [installTarget])

  // Offer the RAM instead of a dead end: the model only fits with part of it
  // in RAM, so tick the CPU (unless the user chose otherwise).
  useEffect(() => {
    if (!placementApplies || cpuTouched) return
    const verdict = placementAssessment.verdict
    if (verdict === "needs_cpu" && !placeCpu) {
      setPlaceCpu(true)
      setCpuAuto(true)
    } else if (cpuAuto && placeCpu && (verdict === "fits_one" || verdict === "split")) {
      setPlaceCpu(false)
      setCpuAuto(false)
    }
  }, [placementApplies, placementAssessment.verdict, placeCpu, cpuAuto, cpuTouched])

  // Re-propose name and deployments whenever the file to download changes.
  useEffect(() => {
    if (!installTarget) {
      setModelKey("")
      setDeployBackends([])
      setDefaultBackend("")
      return
    }
    const ref = installTarget.source === "ollama" ? selectedVariant || installTarget.modelRef : installTarget.modelRef
    setModelKey(suggestModelKey(installTarget.source, ref, selectedFileVariant))
    const preferred = pickDefaultBackend(currentCompat, { gguf: currentIsGguf, variantBackend })
    setDefaultBackend(preferred)
    const initial: BackendType[] = preferred ? [preferred] : []
    // An Ollama pull keeps its Ollama deployment as fallback (server default).
    if (
      installTarget.source === "ollama" &&
      preferred !== "ollama" &&
      currentCompat.some((entry) => entry.backend === "ollama" && entry.installed)
    ) {
      initial.push("ollama")
    }
    setDeployBackends(initial)
  }, [installTarget, selectedVariant, selectedFileVariant, currentCompat, currentIsGguf, variantBackend])

  const toggleDeployBackend = (backend: BackendType, checked: boolean) => {
    const next = checked
      ? [...new Set([...deployBackends, backend])]
      : deployBackends.filter((b) => b !== backend)
    setDeployBackends(next)
    // The default must be one of the deployments being created.
    if (!defaultBackend || !next.includes(defaultBackend)) setDefaultBackend(next[0] ?? "")
  }

  const jobs = useDownloadStore((state) => state.jobs)
  const setJobs = useDownloadStore((state) => state.setJobs)
  const addJob = useDownloadStore((state) => state.addJob)

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQuery(query)
    }, 300)
    return () => window.clearTimeout(timer)
  }, [query])

  const refreshJobs = async () => {
    const list = await api.downloads.list()
    setJobs(list)
  }

  useEffect(() => {
    void refreshJobs().catch(() => {
      // silent bootstrap failure
    })
    const timer = window.setInterval(() => {
      void refreshJobs().catch(() => {
        // silent background refresh failure
      })
    }, 30_000)
    return () => window.clearInterval(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [setJobs])

  // Search both registries. The kind narrows the Hugging Face search on the
  // server (pipeline tags); everything else filters the results here. An
  // empty query lists what is popular, which is what a first visit wants.
  const kind = filters.kind
  useEffect(() => {
    const q = debouncedQuery.trim()
    let active = true
    setLoading(true)

    const searchHf = async (): Promise<HFCardType[]> => {
      if (source === "ollama") return []
      const tasks = kind && kind !== "other" ? HF_TASKS_BY_KIND[kind] : [undefined]
      const lists = await Promise.all(tasks.map((task) => api.registry.searchHF(q, task, 30)))
      const seen = new Set<string>()
      return lists.flat().filter((card) => !seen.has(card.repoId) && Boolean(seen.add(card.repoId)))
    }
    const searchOllama = async (): Promise<OllamaCardType[]> => {
      if (source === "huggingface") return []
      if (kind && !OLLAMA_KINDS.includes(kind)) return []
      return api.registry.searchOllama(q)
    }

    void Promise.allSettled([searchHf(), searchOllama()]).then(([hf, ollama]) => {
      if (!active) return
      setHfResults(hf.status === "fulfilled" ? hf.value : [])
      setOllamaResults(ollama.status === "fulfilled" ? ollama.value : [])
      const failed = [hf, ollama].filter((r) => r.status === "rejected") as PromiseRejectedResult[]
      if (failed.length > 0) {
        const reason = failed[0].reason
        toast.error(reason instanceof Error ? reason.message : "No se pudo buscar")
      }
      setLoading(false)
    })

    return () => {
      active = false
    }
  }, [debouncedQuery, source, kind])

  const allResults = useMemo(
    () => [
      ...ollamaResults.map((card) => fromOllama(card, fitGpus, budget)),
      ...hfResults.map((card) => fromHF(card, fitGpus, budget)),
    ],
    [ollamaResults, hfResults, fitGpus, budget],
  )
  const visible = useMemo(() => applyFilters(allResults, filters), [allResults, filters])
  const visibleOllama = visible.filter((r) => r.source === "ollama")
  const visibleHf = visible.filter((r) => r.source === "huggingface")
  const backendChoices = useMemo(() => backendsIn(allResults), [allResults])
  const activeFilterCount = [filters.size, filters.fit, filters.format, filters.backend, filters.hideGated ? "x" : ""].filter(Boolean).length
  const setFilter = <K extends keyof SearchFilterState>(key: K, value: SearchFilterState[K]) =>
    setFilters((prev) => ({ ...prev, [key]: value }))

  const openInstall = (result: SearchResult) => {
    if (result.hf) {
      const item = result.hf
      setInstallTarget({
        source: "huggingface",
        modelRef: item.repoId,
        title: item.modelName,
        backendOptions: item.backendOptions,
        compatibleBackends: item.compatibleBackends,
      })
      // Reset so a previous repo's choice never leaks into the next install.
      setSelectedBackendType("")
    } else if (result.ollama) {
      const item = result.ollama
      setInstallTarget({
        source: "ollama",
        modelRef: item.name,
        title: item.name,
        ollamaBase: item.name,
        compatibleBackends: item.compatibleBackends,
      })
    }
  }

  useEffect(() => {
    const target = installTarget
    if (!target) {
      setOllamaVariants([])
      setSelectedVariant("")
      setHfVariants([])
      setSelectedHFVariantId("")
      setVariantLoading(false)
      return
    }

    if (target.source === "huggingface") {
      let active = true
      setVariantLoading(true)
      setHfVariants([])
      setSelectedHFVariantId("")

      void api.registry
        .getHFVariants(target.modelRef)
        .then((variants) => {
          if (!active) return
          setHfVariants(variants)
          // The file that best fits this machine. GGUF files first when
          // llama.cpp can serve them (or vLLM cannot): a safetensors repo
          // next to its GGUFs would otherwise win just by being bigger.
          const installed = (b: BackendType) =>
            (target.compatibleBackends ?? []).some((c) => c.backend === b && c.installed)
          const gguf = variants.filter((v) => isGgufVariant(v))
          const pool =
            gguf.length > 0 && (LLAMA_FAMILY.some(installed) || !installed("vllm")) ? gguf : variants
          const { gpus: g, budget: b } = fitRef.current
          const best = pickBestVariant(
            pool.map((v) => ({
              id: v.variantId,
              sizeGb: v.sizeGb,
              quantization: v.quantization,
              isDefault: v.isDefault,
              eligible: v.installable !== false,
            })),
            g,
            b,
          )
          const preferred = best ?? (variants.find((v) => v.isDefault) ?? variants[0])?.variantId
          if (preferred) setSelectedHFVariantId(preferred)
        })
        .catch((err) => {
          if (!active) return
          toast.error(err instanceof Error ? err.message : "No se pudieron cargar variantes HF")
        })
        .finally(() => {
          if (active) setVariantLoading(false)
        })

      return () => {
        active = false
      }
    }

    let active = true
    setVariantLoading(true)
    setOllamaVariants([])
    setSelectedVariant(target.modelRef)

    void api.registry
      .getOllamaVariants(target.ollamaBase ?? target.modelRef.split(":", 1)[0])
      .then((variants) => {
        if (!active) return
        setOllamaVariants(variants)
        const { gpus: g, budget: b } = fitRef.current
        const best = pickBestVariant(
          variants
            .filter((v) => isPlainOllamaTag(v.tag))
            .map((v) => ({
              id: v.name,
              sizeGb: ollamaWeightsGb(v),
              quantization: v.quantization,
              isDefault: v.tag === "latest",
            })),
          g,
          b,
        )
        const preferred = best ?? (variants.find((v) => v.tag === "latest") ?? variants[0])?.name
        if (preferred) setSelectedVariant(preferred)
      })
      .catch((err) => {
        if (!active) return
        toast.error(err instanceof Error ? err.message : "No se pudieron cargar variantes")
      })
      .finally(() => {
        if (active) setVariantLoading(false)
      })

    return () => {
      active = false
    }
  }, [installTarget])

  const fitLabel = (sizeGb: number | null | undefined) => {
    const label = VARIANT_FIT_LABEL[variantFit(sizeGb, fitGpus, budget)]
    return label ? ` · ${label}` : ""
  }

  const install = async () => {
    if (!installTarget) return
    if (selectedHFVariant && selectedHFVariant.installable === false) {
      toast.error(selectedHFVariant.compatibilityReason ?? "Esta variante no es compatible con el stack actual")
      return
    }
    const modelRef = installTarget.source === "ollama" ? (selectedVariant || installTarget.modelRef) : installTarget.modelRef
    const artifact = installTarget.source === "huggingface" ? (selectedHFVariant?.artifact ?? null) : null

    const key = modelKey.trim()
    if (/\s/.test(key)) {
      toast.error("El nombre del modelo no puede contener espacios")
      return
    }
    const useDeployments = currentCompat.length > 0
    if (useDeployments && (deployBackends.length === 0 || !defaultBackend)) {
      toast.error(
        noBackendInstalled
          ? "Ningún backend compatible está instalado: instálalo en Backends primero"
          : "Elige al menos un backend y cuál sirve el nombre del modelo",
      )
      return
    }

    // With compatibility data the dialog picks the deployments; without it
    // (older server) fall back to the explicit choice, then the variant's own
    // backend, then nothing (the server infers).
    const chosenBackend: BackendType | null = useDeployments
      ? (defaultBackend as BackendType)
      : installTarget.source === "ollama"
        ? null
        : ((selectedBackendType || selectedHFVariant?.backendType || null) as BackendType | null)
    const deploymentConfig = {
      ...(key ? { modelKey: key } : {}),
      ...(useDeployments
        ? {
            defaultBackend: defaultBackend as BackendType,
            // Default first; the server skips it when creating the extras.
            backends: [
              defaultBackend as BackendType,
              ...deployBackends.filter((b) => b !== defaultBackend),
            ],
          }
        : {}),
    }
    const registerConfig = {
      ...(installTarget.source === "huggingface"
        ? toRecipeRegisterConfig(
            installTarget.title,
            loadPolicy,
            selectedHFVariant,
            chosenBackend,
          )
        : {
            displayName: installTarget.title,
            loadPolicy,
            ...(chosenBackend ? { backendType: chosenBackend } : {}),
          }),
      ...deploymentConfig,
      ...(placementApplies ? { placement: { gpus: selectedPlaceGpus, cpu: placeCpu } } : {}),
    }
    try {
      const job = await api.downloads.enqueue(
        installTarget.source,
        modelRef,
        artifact,
        registerConfig,
        installTarget.source === "huggingface" ? (selectedHFVariant?.companionFiles ?? null) : null,
      )
      addJob(job)
      toast.success(
        `Descargando ${key || modelRef}. Al terminar queda configurado; el progreso y los avisos, en Descargas.`,
      )
      setInstallTarget(null)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo iniciar descarga")
    }
  }

  const clearHistory = async () => {
    try {
      const result = await api.downloads.clearHistory()
      setJobs(jobs.filter((j) => j.status === "queued" || j.status === "downloading"))
      toast.success(`${result.deleted} jobs eliminados`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo limpiar historial")
    }
  }

  const renderSection = (title: string, items: SearchResult[]) => (
    <section className="space-y-2" key={title}>
      <h2 className="text-sm font-medium text-muted-foreground">
        {title} <span className="text-xs">({items.length})</span>
      </h2>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {items.map((result) => (
          <ModelResultCard key={result.key} result={result} onInstall={openInstall} />
        ))}
      </div>
    </section>
  )

  return (
    <div className="space-y-4 pb-32">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-semibold">Get models</h1>
          <p className="text-muted-foreground">
            Busca en Hugging Face y en la biblioteca de Ollama. Cada resultado dice si cabe en este
            servidor; al instalar se elige la variante que mejor encaja y se preconfigura sola.
          </p>
        </div>
        {jobs.some((j) => j.status === "failed" || j.status === "cancelled" || j.status === "completed") && (
          <button
            type="button"
            onClick={() => void clearHistory()}
            className="rounded-md border border-border px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted"
          >
            Limpiar historial de descargas
          </button>
        )}
      </div>

      <HardwareStrip gpus={fitGpus} budget={budget} />

      <RecommendationsSection />

      <div className="space-y-3 rounded-lg border border-border bg-card p-3">
        <div className="relative">
          {loading ? (
            <div className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin rounded-full border-2 border-primary border-t-transparent" />
          ) : (
            <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
          )}
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Buscar por nombre: qwen3, gemma, bge-m3, whisper…  (vacío = lo más popular)"
            aria-label="Buscar modelo"
            className="w-full rounded-lg border border-border bg-background py-2 pl-10 pr-9 focus:outline-none focus:ring-2 focus:ring-primary/50"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Borrar búsqueda"
              className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
            >
              <X size={14} />
            </button>
          )}
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Tipo de modelo">
          {([["", "Todos"], ...Object.entries(KIND_LABELS)] as [ModelKind | "", string][]).map(([value, label]) => (
            <button
              key={value || "all"}
              type="button"
              aria-pressed={filters.kind === value}
              onClick={() => setFilter("kind", value)}
              className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                filters.kind === value
                  ? "border-primary bg-primary/15 text-primary"
                  : "border-border text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          <FilterSelect<SourceFilter>
            label="Repositorio"
            value={source}
            onChange={setSource}
            options={[
              { value: "all", label: "Todos" },
              { value: "huggingface", label: "Hugging Face" },
              { value: "ollama", label: "Ollama" },
            ]}
          />
          <FilterSelect<SizeFilter>
            label="Tamaño"
            value={filters.size}
            onChange={(v) => setFilter("size", v)}
            options={[
              { value: "", label: "Cualquiera" },
              ...Object.entries(SIZE_LABELS).map(([value, label]) => ({ value: value as SizeFilter, label })),
            ]}
          />
          <FilterSelect<FitFilter>
            label="En este servidor"
            value={filters.fit}
            onChange={(v) => setFilter("fit", v)}
            options={[
              { value: "", label: "Todo" },
              { value: "gpu", label: "Cabe en GPU" },
              { value: "ram", label: "Cabe (con RAM)" },
            ]}
          />
          <FilterSelect<SearchFilterState["format"]>
            label="Formato"
            value={filters.format}
            onChange={(v) => setFilter("format", v)}
            options={[
              { value: "", label: "Cualquiera" },
              { value: "gguf", label: "GGUF (cuantizado)" },
              { value: "safetensors", label: "Safetensors" },
            ]}
          />
          <FilterSelect<SearchFilterState["backend"]>
            label="Backend"
            value={filters.backend}
            onChange={(v) => setFilter("backend", v)}
            options={[
              { value: "", label: "Cualquiera" },
              { value: "installed", label: "Solo instalados" },
              ...backendChoices.map((b) => ({ value: b, label: backendLabel(b) })),
            ]}
          />
          <label className="flex items-end gap-2 pb-1.5 text-xs text-muted-foreground">
            <input
              type="checkbox"
              checked={filters.hideGated}
              onChange={(event) => setFilter("hideGated", event.target.checked)}
            />
            Ocultar gated
          </label>
        </div>
        {activeFilterCount > 0 && (
          <button
            type="button"
            onClick={() => setFilters((prev) => ({ ...EMPTY_FILTERS, kind: prev.kind }))}
            className="text-xs text-primary hover:underline"
          >
            Quitar filtros ({activeFilterCount})
          </button>
        )}
      </div>

      {!query && (
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
          Prueba:
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setQuery(s)}
              className="rounded-full bg-muted px-2.5 py-0.5 text-foreground hover:bg-muted/70"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {loading && visible.length === 0 ? (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div key={`skeleton-${idx}`} className="h-36 animate-pulse rounded-lg bg-muted" />
          ))}
        </div>
      ) : visible.length === 0 ? (
        <p className="rounded-lg border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
          {allResults.length > 0
            ? `Ningún resultado pasa los filtros (${allResults.length} sin filtrar).`
            : "Sin resultados para esta búsqueda."}
        </p>
      ) : (
        <div className="space-y-5">
          {visibleOllama.length > 0 && renderSection("Ollama", visibleOllama)}
          {visibleHf.length > 0 && renderSection("Hugging Face", visibleHf)}
        </div>
      )}

      <Dialog.Root open={Boolean(installTarget)} onOpenChange={(next) => !next && setInstallTarget(null)}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-lg -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
            <Dialog.Title className="text-lg font-semibold">Instalar modelo</Dialog.Title>
            <Dialog.Description className="mt-1 text-sm text-muted-foreground">
              {installTarget?.title}
            </Dialog.Description>

            <div className="mt-4 space-y-3">
              {installTarget?.source === "ollama" && (
                <label className="block text-sm text-muted-foreground">
                  Variante (tamaño / cuantización)
                  <select
                    value={selectedVariant}
                    disabled={variantLoading}
                    onChange={(event) => setSelectedVariant(event.target.value)}
                    className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
                  >
                    {variantLoading ? (
                      <option value="">Cargando variantes...</option>
                    ) : ollamaVariants.length === 0 ? (
                      <option value={installTarget.modelRef}>{installTarget.modelRef}</option>
                    ) : (
                      ollamaVariants.map((variant) => (
                        <option key={variant.name} value={variant.name}>
                          {variant.name}
                          {variant.modelSizeGb
                            ? ` · ${variant.modelSizeGb.toFixed(1)} GB${
                                variant.projectorSizeGb ? ` + ${variant.projectorSizeGb.toFixed(1)} visión` : ""
                              }`
                            : variant.sizeGb
                              ? ` · ${variant.sizeGb.toFixed(1)} GB`
                              : ""}
                          {variant.quantization ? ` · ${variant.quantization}` : ""}
                          {fitLabel(ollamaWeightsGb(variant))}
                        </option>
                      ))
                    )}
                  </select>
                </label>
              )}
              {installTarget?.source === "huggingface" && (
                <>
                  <label className="block text-sm text-muted-foreground">
                    Fichero / variante
                    <select
                      value={selectedHFVariantId}
                      disabled={variantLoading}
                      onChange={(event) => setSelectedHFVariantId(event.target.value)}
                      className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
                    >
                      {variantLoading ? (
                        <option value="">Cargando variantes...</option>
                      ) : hfVariants.length === 0 ? (
                        <option value="">Default</option>
                      ) : (
                        hfVariants.map((variant) => (
                          <option key={variant.variantId} value={variant.variantId}>
                            {hfVariantOptionText(variant)}
                            {variant.installable === false ? " · incompatible" : fitLabel(variant.sizeGb)}
                          </option>
                        ))
                      )}
                    </select>
                  </label>
                  {selectedHFVariant?.compatibilityReason && (
                    <div
                      className={`rounded-md border px-3 py-2 text-sm ${
                        selectedHFVariant.installable === false
                          ? "border-red-500/30 bg-red-500/10 text-red-200"
                          : selectedHFVariant.compatibility === "warning"
                            ? "border-amber-500/30 bg-amber-500/10 text-amber-200"
                            : "border-border bg-background text-muted-foreground"
                      }`}
                    >
                      {selectedHFVariant.compatibilityReason}
                    </div>
                  )}
                  {(selectedHFVariant?.vllmSupport || probePreconfigurationNotice || recipeProbeDifferenceNotice) && (
                    <AdvancedDetails>
                      {selectedHFVariant?.vllmSupport && (
                        <div className="rounded-md border border-border bg-background px-3 py-2 text-xs text-muted-foreground">
                          {`vLLM: ${selectedHFVariant.vllmSupport.label}`}
                          {selectedHFVariant.vllmSupport.modelImpl
                            ? ` · model_impl=${selectedHFVariant.vllmSupport.modelImpl}`
                            : ""}
                          {selectedHFVariant.vllmSupport.runner
                            ? ` · runner=${selectedHFVariant.vllmSupport.runner}`
                            : ""}
                          {selectedHFVariant.vllmSupport.requiredOverrides.length > 0
                            ? ` · requiere ${selectedHFVariant.vllmSupport.requiredOverrides.join(", ")}`
                            : ""}
                          {probeStatusLabel
                            ? ` · probe=${probeStatusLabel}`
                            : ""}
                        </div>
                      )}
                      {selectedHFVariant?.vllmSupport?.runtimeProbe && (
                        <div className="rounded-md border border-sky-500/20 bg-sky-500/10 px-3 py-2 text-xs text-sky-100">
                          {`Recomendacion verificada por probe`}
                          {selectedHFVariant.vllmSupport.runtimeProbe.recommendedModelImpl
                            ? ` · model_impl=${selectedHFVariant.vllmSupport.runtimeProbe.recommendedModelImpl}`
                            : ""}
                          {selectedHFVariant.vllmSupport.runtimeProbe.recommendedRunner
                            ? ` · runner=${selectedHFVariant.vllmSupport.runtimeProbe.recommendedRunner}`
                            : ""}
                          {selectedHFVariant.vllmSupport.runtimeProbe.reason
                            ? ` · ${selectedHFVariant.vllmSupport.runtimeProbe.reason}`
                            : ""}
                          {selectedHFVariant.vllmSupport.runtimeProbe.observedAt
                            ? ` · observado=${selectedHFVariant.vllmSupport.runtimeProbe.observedAt}`
                            : ""}
                          {probeOverrideHint ? ` · ${probeOverrideHint}` : ""}
                        </div>
                      )}
                      {probePreconfigurationNotice && (
                        <div className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                          {probePreconfigurationNotice}
                        </div>
                      )}
                      {recipeProbeDifferenceNotice && (
                        <div className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
                          {recipeProbeDifferenceNotice}
                        </div>
                      )}
                    </AdvancedDetails>
                  )}
                  {selectedHFVariant?.vllmSupport?.recipeId && (
                    <div className="rounded-md border border-emerald-500/20 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-100">
                      {`Al completar la descarga se preconfigurara recipe=${selectedHFVariant.vllmSupport.recipeId}`}
                      {selectedHFVariant.vllmSupport.recipeModelImpl
                        ? ` · recipe_model_impl=${selectedHFVariant.vllmSupport.recipeModelImpl}`
                        : ""}
                      {selectedHFVariant.vllmSupport.recipeRunner
                        ? ` · recipe_runner=${selectedHFVariant.vllmSupport.recipeRunner}`
                        : ""}
                      {Object.keys(selectedHFVariant.vllmSupport.suggestedConfig).length > 0
                        ? ` · ${Object.entries(selectedHFVariant.vllmSupport.suggestedConfig)
                            .map(([key, value]) => `${key}=${typeof value === "string" ? value : JSON.stringify(value)}`)
                            .join(", ")}`
                        : ""}
                    </div>
                  )}
                </>
              )}
              {currentCompat.length > 0 && (
                <div className="space-y-1 text-sm text-muted-foreground">
                  <span className="block">Backends compatibles con este fichero</span>
                  <BackendIcons items={compatibleToItems(currentCompat)} />
                </div>
              )}
              {(needsLlamaInstall || noBackendInstalled) && (
                <div
                  className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-sm text-amber-200"
                  data-testid="backend-missing"
                >
                  {needsLlamaInstall
                    ? "Para este fichero (GGUF) hace falta llama.cpp, que aún no está instalado. "
                    : "Ningún backend que pueda servir este modelo está instalado. "}
                  Instálalo en{" "}
                  <Link to="/backends" className="font-medium underline" onClick={() => setInstallTarget(null)}>
                    Backends
                  </Link>{" "}
                  (descarga ya compilada, unos minutos) y vuelve aquí.
                </div>
              )}
              <label className="block text-sm text-muted-foreground">
                Nombre del modelo
                <input
                  aria-label="Nombre del modelo"
                  value={modelKey}
                  onChange={(event) => setModelKey(event.target.value)}
                  placeholder="nombre público, p. ej. gemma4:e4b"
                  className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-sm text-foreground"
                />
                <span className="mt-1 block text-xs">
                  Nombre con el que se pedirá el modelo en la API. Los demás backends quedan
                  accesibles como «backend/nombre» sin listarse.
                </span>
              </label>
              {currentCompat.length > 0 && (
                <fieldset className="space-y-1.5 rounded-md border border-border px-3 py-2 text-sm">
                  <legend className="px-1 text-muted-foreground">Despliegues a crear</legend>
                  {currentCompat.map((entry) => {
                    const checked = deployBackends.includes(entry.backend)
                    return (
                      <div key={entry.backend} className="flex items-center justify-between gap-2">
                        <label
                          className={`inline-flex items-center gap-2 ${entry.installed ? "" : "text-muted-foreground/60"}`}
                          title={entry.installed ? entry.reason : "no instalado"}
                        >
                          <input
                            type="checkbox"
                            aria-label={`Desplegar con ${entry.backend}`}
                            checked={checked}
                            disabled={!entry.installed}
                            onChange={(event) => toggleDeployBackend(entry.backend, event.target.checked)}
                          />
                          {backendLabel(entry.backend)}
                          {entry.status === "probable" && <span className="text-xs">(probable)</span>}
                          {!entry.installed && <span className="text-xs">(no instalado)</span>}
                        </label>
                        <label className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                          <input
                            type="radio"
                            name="default-backend"
                            aria-label={`Por defecto: ${entry.backend}`}
                            checked={defaultBackend === entry.backend}
                            disabled={!checked}
                            onChange={() => setDefaultBackend(entry.backend)}
                          />
                          por defecto
                        </label>
                      </div>
                    )
                  })}
                  <span className="block text-xs text-muted-foreground">
                    El backend por defecto sirve el nombre del modelo. Se puede cambiar después en Modelos.
                  </span>
                </fieldset>
              )}
              {installTarget?.source !== "ollama" && currentCompat.length === 0 &&
                (() => {
                  // Options the repo actually supports, falling back to the
                  // selected variant's own backend. Only worth a selector when
                  // there is a real choice to make.
                  const options =
                    installTarget?.backendOptions && installTarget.backendOptions.length > 0
                      ? installTarget.backendOptions
                      : selectedHFVariant?.backendType
                        ? [selectedHFVariant.backendType]
                        : []
                  if (options.length < 2) return null
                  return (
                    <label className="block text-sm text-muted-foreground">
                      backend
                      <select
                        value={selectedBackendType || options[0]}
                        onChange={(event) =>
                          setSelectedBackendType(event.target.value as BackendType)
                        }
                        className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
                      >
                        {options.map((option) => (
                          <option key={option} value={option}>
                            {option}
                          </option>
                        ))}
                      </select>
                      <span className="mt-1 block text-xs">
                        Este repositorio se puede servir con varios backends. El elegido
                        queda fijado al registrar el modelo.
                      </span>
                    </label>
                  )
                })()}
              {placementApplies && (
                <DevicePlacementPicker
                  gpus={fitGpus}
                  budget={budget}
                  selected={selectedPlaceGpus}
                  cpu={placeCpu}
                  onChange={({ selected, cpu }) => {
                    setPlaceGpus(selected)
                    if (cpu !== placeCpu) {
                      setCpuTouched(true)
                      setCpuAuto(false)
                    }
                    setPlaceCpu(cpu)
                  }}
                  assessment={placementAssessment}
                />
              )}
              <label className="block text-sm text-muted-foreground">
                load_policy
                <select
                  value={loadPolicy}
                  onChange={(event) => setLoadPolicy(event.target.value as LoadPolicy)}
                  className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
                >
                  <option value="on_demand">on_demand</option>
                  <option value="warm">warm</option>
                  <option value="pin">pin</option>
                </select>
              </label>
            </div>

            <div className="mt-4 flex justify-end gap-2">
              <Dialog.Close className="rounded-md border border-border px-3 py-2 text-sm hover:bg-muted">
                Cancelar
              </Dialog.Close>
              <button
                type="button"
                onClick={() => void install()}
                disabled={
                  selectedHFVariant?.installable === false ||
                  (placementApplies && !placementAssessment.canInstall)
                }
                className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
              >
                Iniciar descarga
              </button>
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>

    </div>
  )
}
