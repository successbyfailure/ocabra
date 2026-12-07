import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import {
  Activity, AlertTriangle, Ban, BarChart3, CheckCircle2, ChevronDown, CircleDot,
  Clipboard, Clock3, Copy, Cpu, CalendarDays, Gauge, GitCommit, ListChecks, Loader2, Pause, Play, Plus,
  RefreshCw, RotateCcw, Save, Search, Server, Star, Terminal, Trash2, X, XCircle,
} from "lucide-react"
import { useSearchParams } from "react-router"
import { toast } from "sonner"
import { api } from "@/api/client"
import { formatDateTime, formatDurationBetween, podReadinessParts } from "@/lib/format"
import type {
  BenchmarkAppCatalog, BenchmarkAttempt, BenchmarkBatteryItem, BenchmarkCloudSpec, BenchmarkMachine, BenchmarkProviders, BenchmarkRun, BenchmarkRunStatus, BenchmarkSchedule,
  BenchmarkScheduleInput, FederationPeer, LogicalModel, BenchmarkWeights,
  ModelProfile,
} from "@/types"
import { BenchmarkCloudFields, CLOUD_NODE, DEFAULT_CLOUD_SPEC } from "./benchmarks/BenchmarkCloudFields"
import { BenchmarkProviderModels } from "./benchmarks/BenchmarkProviderModels"
import { BenchmarkProviderFields, ENVIRONMENT_PROVIDER } from "./benchmarks/BenchmarkProviderFields"
import { BenchmarkDiagnoses } from "./benchmarks/BenchmarkDiagnosis"
import { BenchmarkSpeed } from "./benchmarks/BenchmarkSpeed"
import { BenchmarkResults } from "./benchmarks/BenchmarkResults"
import { BenchmarkResultsDashboard } from "./benchmarks/BenchmarkResultsDashboard"
import { BenchmarkModelRanking } from "./benchmarks/BenchmarkModelRanking"
import { BenchmarkRunsList } from "./benchmarks/BenchmarkRunsList"
import { CaptureStrip, RunCaptures, useCaptureSummary } from "./benchmarks/BenchmarkCaptures"
import { BenchmarkTimeEstimate } from "./benchmarks/BenchmarkTimeEstimate"
import { benchmarkSuiteLabel } from "./benchmarks/benchmarkLabels"
import {
  estimateBenchmarkRemaining, estimateBenchmarkTime, formatEstimatedDuration, matchesBenchmarkDestination,
} from "./benchmarks/benchmarkEstimate"

const ACTIVE_STATUSES: BenchmarkRunStatus[] = [
  "queued", "running", "pausing", "paused", "cancelling",
]

const ACTION_BUTTON = "inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"

const STATUS_LABEL: Record<BenchmarkRunStatus, string> = {
  queued: "En cola", running: "Ejecutando", pausing: "Pausando", paused: "Pausado",
  cancelling: "Cancelando", completed: "Completado", failed: "Fallido", cancelled: "Cancelado",
}

const ATTEMPT_LABEL: Record<BenchmarkAttempt["status"], string> = {
  running: "Ejecutando", interrupted: "Interrumpido", contaminated: "Contaminado",
  completed: "Completado", failed: "Fallido",
}

const PHASE_LABEL: Record<string, string> = {
  queued: "Esperando turno",
  waiting_capacity: "Esperando máquina en la nube",
  preparing_pod: "Preparando el pod (backends y modelos)",
  checkout: "Preparando checkout",
  preparing: "Preparando dataset",
  running: "Ejecutando runner",
  finalizing: "Consolidando resultados",
  pausing: "Deteniendo runner",
  paused: "Pausa manual",
  paused_external_traffic: "Esperando tráfico cero",
  cancelling: "Cancelando",
  cancelled: "Cancelado",
  completed: "Finalizado",
  failed: "Fallido",
}

const TEST_STAGE_LABEL: Record<string, string> = {
  generating: "Generando respuestas",
  scoring: "Calculando puntuación",
  completed: "Prueba completada",
}

const WEEKDAYS = ["L", "M", "X", "J", "V", "S", "D"]

function statusClass(status: BenchmarkRunStatus): string {
  if (status === "completed") return "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
  if (status === "failed") return "border-destructive/40 bg-destructive/10 text-destructive"
  if (status === "paused" || status === "pausing") return "border-amber-500/40 bg-amber-500/10 text-amber-400"
  if (status === "cancelled" || status === "cancelling") return "border-border bg-muted text-muted-foreground"
  return "border-sky-500/40 bg-sky-500/10 text-sky-400"
}

const formatDate = (value: string | null): string => formatDateTime(value)
const formatDuration = (start: string | null, end: string | null): string =>
  formatDurationBetween(start, end)

function suiteProfileArgs(app: string, profile: string): string[] {
  return app === "corrala" ? ["--profile", profile] : []
}

function benchmarkCategories(app: string, suite: string): Set<ModelProfile["category"]> {
  if (app === "ocabra" && suite === "velocidad_embeddings") return new Set(["embedding"])
  if (app === "escriba" && suite === "embeddings") return new Set(["embedding", "rerank"])
  if (app === "escriba" && (suite === "stt" || suite === "stt_diarization")) return new Set(["stt"])
  return new Set(["llm"])
}

/** Lo que necesita el selector de modelos: un perfil local o uno anunciado por un peer. */
export type BenchmarkModelOption = Pick<
  ModelProfile, "profileId" | "baseModelId" | "displayName" | "category" | "isDefault"
> & {
  /** Backend compatible sin desplegar: se crea al medir aquí o se monta en el pod. */
  pending?: boolean
}

/** Backends que un pod sabe montar a partir del fichero de un modelo (core/cloud/preload.py). */
const POD_BACKENDS = new Set(["llamacpp_mks", "llama_cpp", "ollama"])

/**
 * Opciones del selector en este servidor o en un pod: por cada modelo, su
 * perfil público y cualquier otro backend capaz de servir su fichero, esté
 * desplegado o no, pedido como `<backend>/<modelo>` (los nombres derivados
 * como `gemma4:12b-ollama` los rechaza la API de inferencia).
 */
export function localModelOptions(
  profiles: ModelProfile[], logical: LogicalModel[], target: "local" | "cloud",
): BenchmarkModelOption[] {
  const options: BenchmarkModelOption[] = []
  const covered = new Set<string>()
  logical.forEach((model) => {
    const deploymentIds = new Set(model.deployments.map((item) => item.modelId))
    const own = profiles.filter((item) => item.baseModelId && deploymentIds.has(item.baseModelId))
    own.forEach((item) => covered.add(item.profileId))
    const publicOnes = own.filter((item) => model.publicProfiles.includes(item.profileId))
    options.push(...publicOnes)
    const category = publicOnes[0]?.category ?? own[0]?.category ?? "llm"
    model.compatibleBackends.forEach((entry) => {
      if (entry.backend === model.defaultBackend && publicOnes.length > 0) return
      const deployed = model.deployments.some((item) => item.backend === entry.backend)
      if (!deployed && (target === "cloud" ? !POD_BACKENDS.has(entry.backend) : !entry.installed)) return
      const profileId = `${entry.backend}/${model.modelKey}`
      options.push({
        profileId,
        baseModelId: profileId,
        displayName: model.displayName || model.modelKey,
        category,
        isDefault: false,
        pending: !deployed,
      })
    })
  })
  // Lo que no cuelga de un modelo lógico (routers aparte) sigue como estaba.
  options.push(...profiles.filter((item) => !covered.has(item.profileId) && item.baseModelId))
  return options
}

function categoryFromCapabilities(caps: Record<string, boolean> | undefined): ModelProfile["category"] {
  if (!caps) return "llm"
  if (caps.embeddings) return "embedding"
  if (caps.rerank || caps.score) return "rerank"
  if (caps.audio_transcription) return "stt"
  if (caps.tts) return "tts"
  if (caps.image_generation || caps.image_editing) return "image"
  return "llm"
}

/** Perfiles que un nodo de la federación anuncia, como opciones del selector. */
export function peerModelOptions(peer: FederationPeer): BenchmarkModelOption[] {
  return peer.models.flatMap((model) => {
    const profiles = model.profiles.length > 0 ? model.profiles : [model.model_id]
    return profiles.map((profileId, index) => ({
      profileId,
      baseModelId: model.model_id,
      displayName: profileId,
      category: categoryFromCapabilities(model.capabilities),
      isDefault: index === 0,
    }))
  })
}

function profileBackend(profile: BenchmarkModelOption): string {
  return profile.baseModelId?.split("/", 1)[0] ?? "sin backend"
}

function logicalModelId(profile: BenchmarkModelOption): string {
  const value = profile.baseModelId ?? profile.profileId
  return value.includes("/") ? value.slice(value.indexOf("/") + 1) : value
}

export function backendVersionLabel(backend: {
  type: string
  installedVersion?: string | null
  sourceCommit?: string | null
  ociDigest?: string | null
  gitRef?: string | null
}): string {
  const version = backend.installedVersion
    ?? backend.sourceCommit?.slice(0, 12)
    ?? backend.ociDigest?.slice(0, 19)
    ?? backend.gitRef
    ?? "versión no informada"
  return `${backend.type} ${version}`
}

export function benchmarkModelGroups(
  profiles: BenchmarkModelOption[], app: string, suite: string, search = "",
) {
  const needle = search.trim().toLocaleLowerCase()
  const categories = benchmarkCategories(app, suite)
  const groups = new Map<string, BenchmarkModelOption[]>()
  profiles.filter((item) => categories.has(item.category)).forEach((item) => {
    const key = logicalModelId(item)
    groups.set(key, [...(groups.get(key) ?? []), item])
  })
  return [...groups.entries()]
    .map(([key, options]) => ({
      key,
      name: options.find((item) => item.isDefault)?.displayName ?? options[0].displayName ?? key,
      options: options.sort((a, b) => profileBackend(a).localeCompare(profileBackend(b)) || a.profileId.localeCompare(b.profileId)),
    }))
    .filter((group) => !needle || `${group.key} ${group.name} ${group.options.map((item) => `${item.profileId} ${profileBackend(item)}`).join(" ")}`.toLocaleLowerCase().includes(needle))
    .sort((a, b) => a.name.localeCompare(b.name))
}

export function benchmarkPreset(preset: "criba" | "final" | "rendimiento", concurrency: number): BenchmarkBatteryItem[] {
  const concurrencyArgs = ["--concurrency", String(concurrency)]
  if (preset === "rendimiento") return [{ app: "ocabra", suite: "velocidad" }]
  if (preset === "criba") return [
    { app: "ocabra", suite: "rapida" },
    ...["ifeval", "bfcl", "corrala", "escriba", "fulcrum"].map(app => ({
      app, suite: app === "bfcl" ? "criba_mixta" : "criba", suite_args: ["ifeval", "bfcl"].includes(app) ? concurrencyArgs : [],
    })),
    { app: "ocabra", suite: "criba_documentos" },
    { app: "ocabra", suite: "criba_fuentes" },
    { app: "ocabra", suite: "criba_capacidades" },
  ]
  return [
    { app: "ifeval", suite: "full", suite_args: concurrencyArgs },
    { app: "bfcl", suite: "core", suite_args: concurrencyArgs },
    { app: "corrala", suite: "llm", suite_args: ["--profile", "full"] },
    { app: "escriba", suite: "llm" }, { app: "fulcrum", suite: "orquestacion" },
    { app: "ocabra", suite: "documentos" }, { app: "ocabra", suite: "fuentes" },
    { app: "ocabra", suite: "capacidades" },
  ]
}

function workloadArgs(args: string[]): string[] {
  return args.filter((arg, i) => arg !== "--concurrency" && !arg.startsWith("--concurrency=") && args[i - 1] !== "--concurrency")
}

const referenceTests = benchmarkPreset("final", 4)

export function referenceSuite(run: BenchmarkRun): boolean {
  return referenceTests.some(item => item.app === run.app && item.suite === run.suite
    && JSON.stringify(workloadArgs(run.suiteArgs)) === JSON.stringify(workloadArgs(item.suite_args ?? [])))
}

const API_DESTINATION = "__external_api__"
const ENVIRONMENT_PROVIDER_ID = "00000000-0000-0000-0000-000000000001"

export function Benchmarks() {
  const [view, setView] = useState<"overview" | "quality" | "speed" | "runs" | "launch">("overview")
  const [qualityMode, setQualityMode] = useState<"quick" | "full">("quick")
  const [speedRefresh, setSpeedRefresh] = useState(0)
  const captures = useCaptureSummary()
  const [catalog, setCatalog] = useState<BenchmarkAppCatalog[]>([])
  const [profiles, setProfiles] = useState<ModelProfile[]>([])
  const [logicalModels, setLogicalModels] = useState<LogicalModel[]>([])
  const [runs, setRuns] = useState<BenchmarkRun[]>([])
  const [schedules, setSchedules] = useState<BenchmarkSchedule[]>([])
  const [loading, setLoading] = useState(true)
  const [creating, setCreating] = useState(false)
  const [appName, setAppName] = useState("")
  const [suiteName, setSuiteName] = useState("")
  const [models, setModels] = useState<string[]>([])
  const [node, setNode] = useState("")
  const externalBattery = node === API_DESTINATION
  const [providers, setProviders] = useState<BenchmarkProviders>({ providers: [], environmentProvider: false })
  const [provider, setProvider] = useState("")
  const [providerRevision, setProviderRevision] = useState(0)
  const selectedProvider = externalBattery ? (provider === ENVIRONMENT_PROVIDER ? ENVIRONMENT_PROVIDER_ID : provider || null) : null
  const providerReady = !externalBattery || (provider === ENVIRONMENT_PROVIDER
    ? providers.environmentProvider : providers.providers.some(item => item.id === provider))
  const refreshProviders = useCallback(async () => {
    setProviders(await api.benchmarks.providers.list())
    setProviderRevision(revision => revision + 1)
  }, [])
  useEffect(() => {
    if (view === "launch") void refreshProviders().catch(error => toast.error(error instanceof Error ? error.message : "No se pudieron cargar los proveedores"))
  }, [view, refreshProviders])
  const [modelSearch, setModelSearch] = useState("")
  const [revision, setRevision] = useState("")
  const [profile, setProfile] = useState("standard")
  const [autoPause, setAutoPause] = useState(true)
  const [sampling, setSampling] = useState<"benchmark" | "recommended">("benchmark")
  const [cloudSpec, setCloudSpec] = useState<BenchmarkCloudSpec>(DEFAULT_CLOUD_SPEC)
  // Batería: varias pruebas en un solo pedido (con pod propio comparten máquina).
  const [battery, setBattery] = useState<BenchmarkBatteryItem[]>([])
  const [concurrency, setConcurrency] = useState(4)
  const concurrencyArgs = ["--concurrency", String(concurrency)]
  const currentItem = (): BenchmarkBatteryItem => ({ app: appName, suite: suiteName, suite_args: ["ifeval", "bfcl"].includes(appName) ? concurrencyArgs : suiteName === "criba" ? [] : suiteProfileArgs(appName, profile) })
  const sameItem = (a: BenchmarkBatteryItem, b: BenchmarkBatteryItem) =>
    a.app === b.app && a.suite === b.suite && JSON.stringify(a.suite_args ?? []) === JSON.stringify(b.suite_args ?? [])
  // Lo que se encarga: la batería si hay, si no la prueba elegida.
  const orderItems = (): BenchmarkBatteryItem[] => (battery.length > 0 ? battery : [currentItem()])
  const orderFields = () => {
    const [first, ...rest] = orderItems()
    return { app: first.app, suite: first.suite, suiteArgs: first.suite_args ?? [], battery: rest }
  }
  const [cloudReady, setCloudReady] = useState(false)
  useEffect(() => {
    api.federation.cloud.getRunpod().then((info) => setCloudReady(Boolean(info.has_api_key))).catch(() => setCloudReady(false))
  }, [])
  const [peers, setPeers] = useState<FederationPeer[]>([])
  const [scheduleName, setScheduleName] = useState("")
  const [scheduleEnabled, setScheduleEnabled] = useState(false)
  const [scheduleDays, setScheduleDays] = useState<number[]>([0])
  const [scheduleTime, setScheduleTime] = useState("02:00")
  const [scheduleTimezone, setScheduleTimezone] = useState(() => Intl.DateTimeFormat().resolvedOptions().timeZone || "Europe/Madrid")
  const [editingScheduleId, setEditingScheduleId] = useState<string | null>(null)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [logs, setLogs] = useState<Record<string, string[]>>({})
  const [openLogs, setOpenLogs] = useState<Set<string>>(new Set())
  // ?profile=<id> (p. ej. «Medir en Benchmarks» desde Entrenamiento): abre «Lanzar» con ese perfil elegido.
  const [searchParams, setSearchParams] = useSearchParams()
  const preselectProfile = searchParams.get("profile")
  useEffect(() => {
    if (loading || !preselectProfile) return
    if (profiles.some((item) => item.profileId === preselectProfile)) {
      setView("launch")
      setModels([preselectProfile])
      toast.info(`Perfil ${preselectProfile} elegido: escoge la prueba y lánzala`)
    } else {
      toast.warning(`El perfil ${preselectProfile} no está disponible (¿desactivado o sin crear?)`)
    }
    setSearchParams((prev) => {
      const next = new URLSearchParams(prev)
      next.delete("profile")
      return next
    }, { replace: true })
  }, [loading, preselectProfile, profiles, setSearchParams])
  const [runSearch, setRunSearch] = useState("")
  const [statusFilter, setStatusFilter] = useState<"all" | BenchmarkRunStatus>("all")
  const [appFilter, setAppFilter] = useState("all")

  const refresh = useCallback(async () => {
    const [nextRuns, nextSchedules] = await Promise.all([
      api.benchmarks.list(), api.benchmarks.schedules.list(),
    ])
    setRuns(nextRuns)
    setSchedules(nextSchedules)
  }, [])

  useEffect(() => {
    void Promise.all([api.benchmarks.catalog(), api.profiles.listAll(), api.benchmarks.list(), api.benchmarks.schedules.list()])
      .then(([nextCatalog, nextProfiles, nextRuns, nextSchedules]) => {
        setCatalog(nextCatalog)
        setProfiles(nextProfiles.filter((item) => item.enabled && item.profileKind === "execution"))
        setRuns(nextRuns)
        setSchedules(nextSchedules)
        if (nextCatalog.length > 0) {
          setAppName(nextCatalog[0].app)
          setSuiteName(nextCatalog[0].suites[0]?.name ?? "")
          setRevision(nextCatalog[0].defaultRevision)
        }
      })
      .catch((error) => toast.error(error instanceof Error ? error.message : "No se pudieron cargar los benchmarks"))
      .finally(() => setLoading(false))
    // Sin la vista de modelos lógicos, el selector se queda con los perfiles.
    api.logicalModels.list().then(setLogicalModels).catch(() => setLogicalModels([]))
    // Sin federación (o sin permiso para verla) solo se mide aquí.
    api.federation.getPeers()
      .then((items) => setPeers(items.filter((peer) => peer.enabled)))
      .catch(() => setPeers([]))
  }, [])

  const hasActive = runs.some((run) => ACTIVE_STATUSES.includes(run.status))
  useEffect(() => {
    const timer = window.setInterval(() => void refresh().catch(() => undefined), hasActive ? 2_000 : 10_000)
    return () => window.clearInterval(timer)
  }, [hasActive, refresh])

  const selectedApp = catalog.find((item) => item.app === appName)
  const selectedSuite = selectedApp?.suites.find((item) => item.name === suiteName)
  const orders = orderItems()
  const history = useMemo(() => runs.filter(run => matchesBenchmarkDestination(run, {
    providerId: externalBattery ? selectedProvider : null,
    node: externalBattery ? null : node,
    cloud: node === CLOUD_NODE ? cloudSpec : null,
  })), [runs, externalBattery, selectedProvider, node, cloudSpec])
  const estimates = orders.map(item => {
    return estimateBenchmarkTime(history, item.app, item.suite, item.suite_args ?? [], models)
  })
  const selectedPeer = peers.find((peer) => peer.name === node)
  // Lo que se copiará al pod por cada modelo elegido (perfil → su despliegue).
  const podModelIds = useMemo(
    () => models.map((model) => profiles.find((item) => item.profileId === model)?.baseModelId ?? model),
    [models, profiles],
  )
  const modelOptions = useMemo<BenchmarkModelOption[]>(
    () => (selectedPeer
      ? peerModelOptions(selectedPeer)
      : logicalModels.length > 0
        ? localModelOptions(profiles, logicalModels, node === CLOUD_NODE ? "cloud" : "local")
        : profiles),
    [logicalModels, node, profiles, selectedPeer],
  )
  const modelGroups = useMemo(() => {
    return benchmarkModelGroups(modelOptions, appName, suiteName, modelSearch)
  }, [appName, modelSearch, modelOptions, suiteName])
  const visibleProfileIds = useMemo(() => modelGroups.flatMap((group) => group.options.map((item) => item.profileId)), [modelGroups])

  const visibleRuns = useMemo(() => {
    const needle = runSearch.trim().toLocaleLowerCase()
    return runs.filter((run) => (
      (statusFilter === "all" || run.status === statusFilter)
      && (appFilter === "all" || run.app === appFilter)
      && (!needle || `${run.app} ${run.suite} ${run.models.join(" ")} ${run.revision} ${run.node ?? ""}`.toLocaleLowerCase().includes(needle))
    ))
  }, [appFilter, runSearch, runs, statusFilter])

  const changeApp = (value: string) => {
    const app = catalog.find((item) => item.app === value)
    setAppName(value)
    setSuiteName(app?.suites.find(suite => !externalBattery || suite.supportsApi)?.name ?? "")
    setRevision(app?.defaultRevision ?? "")
    setProfile("standard")
    if (!externalBattery) setModels([])
  }

  const changeDestination = (destination: string) => {
    setNode(destination)
    setModels([])
    if (destination === API_DESTINATION) {
      setSampling("benchmark")
      const compatible = (app: string, suite: string) => catalog.find(item => item.app === app)?.suites.some(item => item.name === suite && item.supportsApi)
      if (!battery.every(item => compatible(item.app, item.suite))) setBattery([])
      if (!compatible(appName, suiteName)) changeApp("ocabra")
      if (providers.providers.length === 1 && !providers.environmentProvider && !provider) {
        setProvider(providers.providers[0].id)
      }
    }
  }

  const toggleModel = (model: string) => {
    setModels((current) => current.includes(model)
      ? current.filter((item) => item !== model)
      : [...current, model])
  }

  const createRun = async () => {
    if (!appName || !suiteName || models.length === 0 || !providerReady) {
      toast.error("Selecciona una batería, una suite y al menos un modelo")
      return
    }
    setCreating(true)
    try {
      await api.benchmarks.create({
        ...orderFields(), models, providerId: selectedProvider, revision: battery.length > 1 ? undefined : revision, autoPause: !externalBattery && autoPause, node: node && node !== CLOUD_NODE && !externalBattery ? node : null, sampling: node || externalBattery ? "benchmark" : sampling, cloud: node === CLOUD_NODE ? cloudSpec : null,
      })
      toast.success(battery.length > 1 ? `Batería de ${battery.length} pruebas añadida a la cola` : "Benchmark añadido a la cola")
      setModels([])
      setBattery([])
      await refresh()
      setView("runs")
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo encolar")
    } finally {
      setCreating(false)
    }
  }

  const schedulePayload = (overrides: Partial<BenchmarkScheduleInput> = {}): BenchmarkScheduleInput => ({
    name: scheduleName.trim(), ...orderFields(), models, providerId: selectedProvider, revision: battery.length > 1 ? undefined : revision, autoPause: !externalBattery && autoPause, node: node && node !== CLOUD_NODE && !externalBattery ? node : null, sampling: node || externalBattery ? "benchmark" : sampling, cloud: node === CLOUD_NODE ? cloudSpec : null,
    enabled: scheduleEnabled,
    weekdays: scheduleDays, timeOfDay: scheduleTime, timezone: scheduleTimezone,
    ...overrides,
  })

  const saveSchedule = async () => {
    if (!scheduleName.trim() || !appName || !suiteName || models.length === 0 || !providerReady) {
      toast.error("Pon nombre al plan y selecciona al menos un modelo")
      return
    }
    setCreating(true)
    try {
      if (editingScheduleId) {
        await api.benchmarks.schedules.update(editingScheduleId, schedulePayload())
        toast.success("Plan actualizado")
      } else {
        await api.benchmarks.schedules.create(schedulePayload())
        toast.success(scheduleEnabled ? "Plan programado" : "Plantilla guardada")
      }
      setEditingScheduleId(null)
      setScheduleName("")
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo guardar el plan")
    } finally {
      setCreating(false)
    }
  }

  const editSchedule = (schedule: BenchmarkSchedule) => {
    setEditingScheduleId(schedule.id)
    setScheduleName(schedule.name)
    setAppName(schedule.app === "api" ? "ocabra" : schedule.app)
    setSuiteName(schedule.suite)
    const parallelArgs = [schedule.suiteArgs, ...(schedule.battery ?? []).map(item => item.suite_args ?? [])].find(args => args.includes("--concurrency"))
    setConcurrency(parallelArgs ? Number(parallelArgs[parallelArgs.indexOf("--concurrency") + 1]) : 4)
    setBattery(schedule.battery?.length ? [{ app: schedule.app, suite: schedule.suite, suite_args: schedule.suiteArgs }, ...schedule.battery] : [])
    const usesProvider = Boolean(schedule.providerId) || schedule.app === "api"
    setProvider(schedule.providerId && schedule.providerId !== ENVIRONMENT_PROVIDER_ID
      ? schedule.providerId : usesProvider ? ENVIRONMENT_PROVIDER : "")
    setModels(schedule.models)
    setRevision(schedule.revision)
    setAutoPause(schedule.autoPause)
    setNode(usesProvider ? API_DESTINATION : schedule.cloud ? CLOUD_NODE : schedule.node ?? "")
    setCloudSpec(schedule.cloud ?? DEFAULT_CLOUD_SPEC)
    setSampling(schedule.sampling ?? "benchmark")
    setScheduleEnabled(schedule.enabled)
    setScheduleDays(schedule.weekdays)
    setScheduleTime(schedule.timeOfDay)
    setScheduleTimezone(schedule.timezone)
    const profileIndex = schedule.suiteArgs.indexOf("--profile")
    setProfile(profileIndex >= 0 ? schedule.suiteArgs[profileIndex + 1] ?? "standard" : "standard")
    window.scrollTo({ top: 0, behavior: "smooth" })
  }

  const updateSchedule = async (schedule: BenchmarkSchedule, changes: Partial<BenchmarkScheduleInput>) => {
    setBusyId(schedule.id)
    try {
      await api.benchmarks.schedules.update(schedule.id, {
        name: schedule.name, app: schedule.app, suite: schedule.suite,
        revision: schedule.revision, models: schedule.models, suiteArgs: schedule.suiteArgs,
        autoPause: schedule.autoPause, node: schedule.node ?? null, providerId: schedule.providerId, battery: schedule.battery, sampling: schedule.sampling ?? "benchmark", cloud: schedule.cloud ?? null, enabled: schedule.enabled,
        weekdays: schedule.weekdays, timeOfDay: schedule.timeOfDay,
        timezone: schedule.timezone, ...changes,
      })
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo actualizar el plan")
    } finally { setBusyId(null) }
  }

  const runSchedule = async (schedule: BenchmarkSchedule) => {
    setBusyId(schedule.id)
    try {
      await api.benchmarks.schedules.run(schedule.id)
      toast.success("Plan añadido a la cola")
      await refresh()
      setView("runs")
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo ejecutar el plan")
    } finally { setBusyId(null) }
  }

  const removeSchedule = async (schedule: BenchmarkSchedule) => {
    if (!window.confirm(`¿Eliminar el plan «${schedule.name}»? El histórico se conserva.`)) return
    setBusyId(schedule.id)
    try {
      await api.benchmarks.schedules.remove(schedule.id)
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo eliminar el plan")
    } finally { setBusyId(null) }
  }

  const control = async (run: BenchmarkRun, action: "pause" | "resume" | "cancel") => {
    setBusyId(run.id)
    try {
      await api.benchmarks[action](run.id)
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo cambiar la ejecución")
    } finally {
      setBusyId(null)
    }
  }

  const rerun = async (run: BenchmarkRun) => {
    setBusyId(run.id)
    try {
      await api.benchmarks.create({
        app: run.app, suite: run.suite, models: run.models, revision: run.revision,
        suiteArgs: run.suiteArgs, providerId: run.providerId, autoPause: run.autoPause, node: run.cloud ? null : run.node ?? null, sampling: run.sampling ?? "benchmark", cloud: run.cloud ?? null,
      })
      toast.success("Configuración añadida de nuevo a la cola")
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo repetir la ejecución")
    } finally {
      setBusyId(null)
    }
  }

  const retry = async (run: BenchmarkRun) => {
    setBusyId(run.id)
    try {
      await api.benchmarks.retry(run.id)
      toast.success(`Reintentando desde ${run.models[run.currentModelIndex] ?? "el modelo fallido"}`)
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo reintentar")
    } finally {
      setBusyId(null)
    }
  }

  const setBaseline = async (run: BenchmarkRun) => {
    setBusyId(run.id)
    try {
      await api.benchmarks.baseline(run.id)
      toast.success("Referencia histórica actualizada")
      await refresh()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo fijar la referencia")
    } finally { setBusyId(null) }
  }

  const loadLog = async (runId: string, open = true) => {
    try {
      const response = await api.benchmarks.log(runId, 2_000)
      setLogs((current) => ({ ...current, [runId]: response.lines }))
      if (open) setOpenLogs((current) => new Set(current).add(runId))
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "No se pudo leer el log")
    }
  }

  const toggleLog = (runId: string) => {
    if (openLogs.has(runId)) {
      setOpenLogs((current) => {
        const next = new Set(current)
        next.delete(runId)
        return next
      })
    } else {
      void loadLog(runId)
    }
  }

  const summary = {
    active: runs.filter((run) => ACTIVE_STATUSES.includes(run.status)).length,
    completed: runs.filter((run) => run.status === "completed").length,
    failed: runs.filter((run) => run.status === "failed").length,
    contaminated: runs.reduce((total, run) => total + run.contaminatedAttempts, 0),
  }

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-semibold">
            <BarChart3 size={22} className="text-primary" /> Benchmarks
          </h1>
          <p className="mt-1 max-w-3xl text-sm text-muted-foreground">
            Compara modelos por capacidad, hardware y backend.
          </p>
        </div>
        <button type="button" onClick={() => view === "speed" ? setSpeedRefresh(key => key + 1) : void refresh()} className={ACTION_BUTTON}>
          <RefreshCw size={14} /> Actualizar
        </button>
      </header>

      <nav className="flex w-full gap-1 overflow-x-auto rounded-xl border border-border bg-card p-1" aria-label="Secciones de benchmarks">
        {([
          ["overview", "Resumen", <BarChart3 size={15} />, 0],
          ["quality", "Calidad", <ListChecks size={15} />, 0],
          ["speed", "Rendimiento", <Gauge size={15} />, 0],
          ["runs", "Ejecuciones", <ListChecks size={15} />, summary.active],
          ["launch", "Nueva prueba", <Plus size={15} />, schedules.filter((schedule) => schedule.enabled).length],
        ] as const).map(([key, label, icon, count]) => (
          <button key={key} type="button" onClick={() => setView(key)} className={`inline-flex min-w-max flex-1 items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-sm font-medium transition-colors ${view === key ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:bg-muted hover:text-foreground"}`}>
            {icon}{label}{count > 0 && <span className={`rounded-full px-1.5 py-0.5 text-[10px] ${view === key ? "bg-primary-foreground/15" : "bg-muted"}`}>{count}</span>}
          </button>
        ))}
      </nav>

      {view === "overview" && <>
        <div className="grid gap-3 sm:grid-cols-3">
          <SummaryCard icon={<CheckCircle2 size={16} />} label="Ejecuciones con resultado" value={runs.filter(run => run.status === "completed" && Object.keys(run.result).length > 0).length} tone="emerald" />
          <SummaryCard icon={<Cpu size={16} />} label="Modelos medidos" value={new Set(runs.flatMap(run => run.models)).size} tone="sky" />
          <SummaryCard icon={<Gauge size={16} />} label="Entornos observados" value={new Set(runs.flatMap(run => run.attempts.map(attempt => attempt.environment.hardware?.gpus?.map(gpu => gpu.name).filter(Boolean).join(" + ") || attempt.environment.provider?.name || run.node || "hub"))).size} tone="amber" />
        </div>
        <BenchmarkModelRanking runs={runs} />
      </>}
      {view === "quality" && <>
        <section className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card p-3">
          <div><h2 className="text-sm font-medium">Profundidad de evaluación</h2><p className="text-xs text-muted-foreground">La criba orienta rápido; el completo confirma con baterías más largas.</p></div>
          <div className="inline-flex rounded-lg border border-border bg-background p-1" role="tablist" aria-label="Profundidad de evaluación">
            <button type="button" role="tab" aria-selected={qualityMode === "quick"} onClick={() => setQualityMode("quick")} className={`rounded-md px-3 py-1.5 text-xs ${qualityMode === "quick" ? "bg-primary text-primary-foreground" : "text-muted-foreground"}`}>Criba rápida</button>
            <button type="button" role="tab" aria-selected={qualityMode === "full"} onClick={() => setQualityMode("full")} className={`rounded-md px-3 py-1.5 text-xs ${qualityMode === "full" ? "bg-primary text-primary-foreground" : "text-muted-foreground"}`}>Evaluación completa</button>
          </div>
        </section>
        <BenchmarkResultsDashboard runs={qualityMode === "quick" ? runs.filter(run => run.suite.startsWith("criba") || (run.app === "ocabra" && run.suite === "rapida")) : runs.filter(referenceSuite)} compareOnly onPrepareFull={qualityMode === "quick" ? run => {
        const items = benchmarkPreset("final", concurrency)
        setBattery(items)
        setAppName(items[0].app)
        setSuiteName(items[0].suite)
        setModels(Object.keys(run.result))
        setEditingScheduleId(null)
        setScheduleName("")
        setRevision("")
        const api = Boolean(run.providerId) || run.app === "api"
        setProvider(run.providerId && run.providerId !== ENVIRONMENT_PROVIDER_ID ? run.providerId : api ? ENVIRONMENT_PROVIDER : "")
        setNode(api ? API_DESTINATION : run.cloud ? CLOUD_NODE : run.node ?? "")
        setCloudSpec(run.cloud ?? DEFAULT_CLOUD_SPEC)
        setSampling(run.sampling ?? "benchmark")
        setAutoPause(run.autoPause)
        setView("launch")
      } : undefined} />
      </>}
      {view === "speed" && <BenchmarkSpeed key={speedRefresh} />}

      {view === "runs" && <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <SummaryCard icon={<CircleDot size={16} />} label="En curso" value={summary.active} tone="sky" />
        <SummaryCard icon={<CheckCircle2 size={16} />} label="Completadas" value={summary.completed} tone="emerald" />
        <SummaryCard icon={<XCircle size={16} />} label="Fallidas" value={summary.failed} tone="red" />
        <SummaryCard icon={<AlertTriangle size={16} />} label="Intentos descartados" value={summary.contaminated} tone="amber" />
      </div>}

      {view === "launch" && <>
      <section className="rounded-xl border border-border bg-card">
        <div className="flex items-center gap-2 border-b border-border px-4 py-3">
          <Plus size={17} className="text-primary" />
          <div>
            <h2 className="font-medium">Nueva ejecución</h2>
            <p className="text-xs text-muted-foreground">{externalBattery ? "La prueba usa la cola del proveedor. Escriba también usa el hub para embeddings." : "Cada modelo se ejecuta de forma secuencial y aislada."}</p>
          </div>
        </div>

        <div className="space-y-5 p-4">
          <div className="space-y-1.5" data-testid="benchmark-node">
            <label className="flex items-center gap-2 text-sm font-medium" htmlFor="benchmark-node-select"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-primary text-[11px] text-primary-foreground">1</span>Dónde ejecutar</label>
            <select
              id="benchmark-node-select"
              value={node}
              onChange={event => changeDestination(event.target.value)}
              className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
            >
              <option value="">Este nodo</option>
              {catalog.some(item => item.app === "api") && <option value={API_DESTINATION}>Proveedor API…</option>}
              {cloudReady && <option value={CLOUD_NODE}>Pod nuevo en RunPod…</option>}
              {peers.map((peer) => (
                <option key={peer.peer_id} value={peer.name} disabled={!peer.online}>
                  {peer.name}{peer.online ? "" : " (desconectado)"}
                  {peer.gpus.length > 0 ? ` · ${peer.gpus.map((gpu) => gpu.name).join(" + ")}` : ""}
                </option>
              ))}
            </select>
            {node === CLOUD_NODE && <BenchmarkCloudFields value={cloudSpec} onChange={setCloudSpec} modelIds={podModelIds} />}
            {selectedPeer && (
              <p className="text-xs text-muted-foreground">
                El runner sigue aquí y cada petición va forzada a {selectedPeer.name}. El túnel añade
                latencia al TTFT y a la duración, no a los tokens/s ni a los fps.
                {selectedPeer.access_level !== "full" && " Sin acceso completo no se puede comprobar su tráfico propio: la medida quedará sin verificar."}
              </p>
            )}
          </div>
          <div className="space-y-2">
            <span className="flex items-center gap-2 text-sm font-medium"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-primary text-[11px] text-primary-foreground">2</span>Qué quieres medir</span>
            <div className="grid gap-2 sm:grid-cols-3">
            {(["criba", "final", "rendimiento"] as const).map(preset => {
              const presetItems = benchmarkPreset(preset, concurrency)
              const selected = battery.length === presetItems.length && battery.every((item, index) => sameItem(item, presetItems[index]))
              const descriptions = { criba: "Orientación rápida de calidad y capacidades.", final: "Evaluación profunda para confirmar una decisión.", rendimiento: "Velocidad, latencia y concurrencia ×1–×4." }
              return <button key={preset} type="button" className={`rounded-lg border p-3 text-left transition-colors ${selected ? "border-primary bg-primary/10" : "border-border hover:bg-muted/50"}`} onClick={() => {
                const items = benchmarkPreset(preset, concurrency)
                setBattery(items)
                setRevision("")
                setAppName(items[0].app)
                setSuiteName(items[0].suite)
                if (!externalBattery) setModels(current => current.filter(id => modelOptions.some(option => option.profileId === id && option.category === "llm")))
              }}><span className="block text-sm font-medium">{preset === "criba" ? "Criba rápida" : preset === "final" ? "Evaluación completa" : "Rendimiento"}</span><span className="mt-1 block text-xs text-muted-foreground">{descriptions[preset]}</span></button>
            })}
            </div>
          </div>
          <details className="rounded-lg border border-border p-3">
            <summary className="mb-2 cursor-pointer text-sm font-medium">Configuración personalizada · elegir una prueba concreta</summary>
            <div className="grid gap-2 md:grid-cols-2">
              {catalog.filter(item => item.app !== "api" && (!externalBattery || item.suites.some(suite => suite.supportsApi))).map((item) => (
                <button
                  key={item.app}
                  type="button"
                  onClick={() => changeApp(item.app)}
                  className={`rounded-lg border p-3 text-left transition-colors ${appName === item.app ? "border-primary bg-primary/10" : "border-border hover:bg-muted/50"}`}
                >
                  <span className="font-mono text-sm font-semibold">{item.app}</span>
                  <span className="mt-1 block text-xs text-muted-foreground">{item.description}</span>
                </button>
              ))}
            </div>
          </details>

          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(320px,0.8fr)]">
            <div className="space-y-3">
              {externalBattery && <BenchmarkProviderFields data={providers} value={provider} onChange={id => {
                if (id !== provider) setModels([])
                setProvider(id)
              }} onSaved={refreshProviders} />}
              <div className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-2 text-sm font-medium"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-primary text-[11px] text-primary-foreground">3</span>Modelos compatibles</label>
                {!externalBattery && <div className="flex gap-2 text-xs">
                  <button type="button" onClick={() => setModels((current) => Array.from(new Set([...current, ...visibleProfileIds])))} className="text-primary hover:underline">Seleccionar visibles</button>
                  <button type="button" onClick={() => setModels([])} className="text-muted-foreground hover:underline">Limpiar</button>
                </div>}
              </div>
              {externalBattery ? providerReady && (
                <BenchmarkProviderModels
                  key={`${provider}/${providerRevision}`} provider={provider} selected={models}
                  onToggle={toggleModel}
                  onAdd={ids => setModels(current => [...new Set([...current, ...ids])])}
                />
              ) : <>
              <div className="relative">
                <Search size={14} className="absolute left-3 top-2.5 text-muted-foreground" />
                <input value={modelSearch} onChange={(event) => setModelSearch(event.target.value)} placeholder="Buscar perfil de ejecución…" className="w-full rounded-md border border-border bg-background py-2 pl-9 pr-3 text-sm" />
              </div>
              <div className="max-h-72 space-y-1 overflow-y-auto rounded-lg border border-border bg-background p-1.5">
                {modelGroups.map((group) => (
                  <div key={group.key} className="rounded-md border border-transparent px-2 py-2 hover:border-border hover:bg-muted/40">
                    <div className="min-w-0"><span className="block truncate text-sm font-medium">{group.name}</span><span className="block truncate font-mono text-[11px] text-muted-foreground">{group.key}</span></div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {group.options.map((item) => {
                        const backend = profileBackend(item)
                        const sameBackend = group.options.filter((candidate) => profileBackend(candidate) === backend).length > 1
                        const selected = models.includes(item.profileId)
                        return <button key={item.profileId} type="button" onClick={() => toggleModel(item.profileId)} title={item.pending ? `${item.profileId} · sin desplegar: ${node === CLOUD_NODE ? "el pod lo monta con este backend" : "se despliega aquí al medir"}` : `${item.profileId} · ${item.baseModelId ?? ""}`} className={`rounded-full border px-2 py-1 text-[11px] transition-colors ${selected ? "border-primary bg-primary text-primary-foreground" : "border-border bg-card text-muted-foreground hover:border-primary/60 hover:text-foreground"}`}>{backend}{sameBackend ? ` · ${item.profileId}` : ""}{item.pending ? " · se instalará" : ""}</button>
                      })}
                    </div>
                  </div>
                ))}
                {modelGroups.length === 0 && <p className="p-4 text-center text-xs text-muted-foreground">{selectedPeer ? `${selectedPeer.name} no anuncia modelos compatibles con esta suite (los nodos antiguos solo anuncian los que tienen cargados).` : "No hay modelos compatibles con esta suite."}</p>}
              </div>
              </>}
              {models.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {models.map((model) => (
                    <button key={model} type="button" onClick={() => toggleModel(model)} className="inline-flex items-center gap-1 rounded-full bg-primary/10 px-2 py-1 font-mono text-[11px] text-primary">
                      {model} <X size={11} />
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="space-y-4">
              <label className="block space-y-1 text-sm">
                <span className="font-medium">Suite</span>
                <select value={suiteName} onChange={(event) => { setSuiteName(event.target.value); if (!externalBattery) setModels([]) }} className="w-full rounded-md border border-border bg-background px-3 py-2">
                  {selectedApp?.suites.filter(item => !externalBattery || item.supportsApi).map((item) => <option key={item.name} value={item.name}>{benchmarkSuiteLabel(appName, item.name)}</option>)}
                </select>
                <span className="block text-xs text-muted-foreground">{selectedSuite?.description} {selectedSuite?.resumable ? "Admite reanudación." : ""}</span>
              </label>

              {appName === "corrala" && suiteName !== "criba" && (
                <label className="block space-y-1 text-sm">
                  <span className="font-medium">Perfil de coste</span>
                  <select value={profile} onChange={(event) => setProfile(event.target.value)} className="w-full rounded-md border border-border bg-background px-3 py-2">
                    <option value="quick">Quick · 34 casos</option><option value="standard">Standard · 54 casos</option>
                    <option value="full">Full · 83 casos</option><option value="final">Final · 83 casos × 3</option>
                  </select>
                </label>
              )}

              {!externalBattery && <label className="block text-sm">
                <span className="font-medium">Muestreo</span>
                <select value={sampling} onChange={(event) => setSampling(event.target.value as "benchmark" | "recommended")} disabled={Boolean(node)} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 text-sm">
                  <option value="benchmark">El de cada benchmark</option>
                  <option value="recommended">El del fabricante (ficha de Hugging Face)</option>
                </select>
                <span className="mt-1 block text-xs text-muted-foreground">{sampling === "recommended" ? "oCabra pisa en el servidor temperatura, top_p, top_k, min_p y penalizaciones de las peticiones del benchmark. No cuenta en el ranking." : node ? "En un nodo remoto solo se mide con el del benchmark." : "Lo que mande cada runner (IFEval temperatura 0, BFCL 0.001…)."}</span>
              </label>}

              {!externalBattery && <label className="flex items-start gap-2 rounded-lg border border-border p-3 text-sm">
                <input type="checkbox" checked={autoPause} onChange={(event) => setAutoPause(event.target.checked)} className="mt-1" />
                <span><span className="font-medium">Proteger el tráfico real</span><span className="block text-xs text-muted-foreground">Pausa, espera a que el servidor quede libre y repite el intento afectado.</span></span>
              </label>}

              {orders.length === 1 ? <BenchmarkTimeEstimate estimate={estimates[0]} needsPreparation={selectedSuite?.needsPreparation ?? false} autoPause={!externalBattery && autoPause} /> : models.length > 0 && (
                <details className="rounded-lg border border-border p-3 text-sm">
                  <summary className="cursor-pointer">Tiempo estimado de la batería{externalBattery && models.length > 1 ? " en serie" : ""} · {formatEstimatedDuration(estimates.reduce((sum, item) => sum + (item?.lowerSeconds ?? 0), 0))}–{formatEstimatedDuration(estimates.reduce((sum, item) => sum + (item?.upperSeconds ?? 0), 0))}</summary>
                  {orders.map((item, i) => <p key={i} className="mt-2 text-xs">{benchmarkSuiteLabel(item.app, item.suite)} · {formatEstimatedDuration(estimates[i]?.seconds ?? 0)} · {estimates[i]?.historicalModels ?? 0}/{models.length} modelos con histórico</p>)}
                </details>
              )}

              <details className="rounded-lg border border-border p-3 text-sm">
                <summary className="flex cursor-pointer list-none items-center justify-between font-medium">Opciones avanzadas <ChevronDown size={14} /></summary>
                <label className="mt-3 block">Máximo de casos simultáneos en BFCL e IFEval <input type="number" min={1} max={32} value={concurrency} onChange={e => {
                  const limit = Math.max(1, Math.min(32, Math.floor(Number(e.target.value))))
                  setConcurrency(limit)
                  setBattery(items => items.map(item => {
                    if (!["ifeval", "bfcl"].includes(item.app)) return item
                    const args = workloadArgs(item.suite_args ?? [])
                    return { ...item, suite_args: [...args, "--concurrency", String(limit)] }
                  }))
                }} className="w-16 rounded border bg-background px-1" /></label>
                <label className="mt-3 block space-y-1"><span className="text-xs text-muted-foreground">Revisión Git</span><input value={revision} onChange={(event) => setRevision(event.target.value)} className="w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-xs" /></label>
              </details>

              <details className="rounded-lg border border-border p-3 text-sm" open={Boolean(editingScheduleId)}>
                <summary className="flex cursor-pointer list-none items-center justify-between font-medium"><span className="inline-flex items-center gap-1.5"><CalendarDays size={14} /> Guardar como plan</span><ChevronDown size={14} /></summary>
                <div className="mt-3 space-y-3">
                  <label className="block space-y-1"><span className="text-xs text-muted-foreground">Nombre</span><input value={scheduleName} onChange={(event) => setScheduleName(event.target.value)} placeholder="IFEval nocturno" className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" /></label>
                  <label className="flex items-center gap-2"><input type="checkbox" checked={scheduleEnabled} onChange={(event) => setScheduleEnabled(event.target.checked)} /><span>Programación activa</span></label>
                  <div className="flex flex-wrap gap-1.5">{WEEKDAYS.map((day, index) => <button key={day} type="button" onClick={() => setScheduleDays((current) => current.includes(index) ? current.length > 1 ? current.filter((value) => value !== index) : current : [...current, index].sort())} className={`h-8 w-8 rounded-full border text-xs ${scheduleDays.includes(index) ? "border-primary bg-primary text-primary-foreground" : "border-border text-muted-foreground"}`}>{day}</button>)}</div>
                  <div className="grid grid-cols-2 gap-2"><label className="space-y-1"><span className="text-xs text-muted-foreground">Hora</span><input type="time" value={scheduleTime} onChange={(event) => setScheduleTime(event.target.value)} className="w-full rounded-md border border-border bg-background px-2 py-2" /></label><label className="space-y-1"><span className="text-xs text-muted-foreground">Zona</span><input value={scheduleTimezone} onChange={(event) => setScheduleTimezone(event.target.value)} className="w-full rounded-md border border-border bg-background px-2 py-2 text-xs" /></label></div>
                  <button type="button" onClick={() => void saveSchedule()} disabled={creating || models.length === 0 || !scheduleName.trim() || !providerReady} className={ACTION_BUTTON}><Save size={13} /> {editingScheduleId ? "Actualizar plan" : "Guardar plan"}</button>
                  {editingScheduleId && <button type="button" onClick={() => { setEditingScheduleId(null); setScheduleName("") }} className="ml-2 text-xs text-muted-foreground hover:underline">Cancelar edición</button>}
                </div>
              </details>

              <div className="rounded-lg border border-border p-3 text-sm" data-testid="benchmark-battery">
                <div className="flex items-center justify-between gap-2">
                  <span><span className="flex items-center gap-2 font-medium"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-primary text-[11px] text-primary-foreground">4</span>Revisar batería</span><span className="mt-1 block text-xs text-muted-foreground">Varias pruebas con los mismos modelos{node === CLOUD_NODE ? " y el mismo pod (se apaga al terminar la última)" : ""}.</span></span>
                  <button
                    type="button"
                    disabled={!appName || !suiteName || battery.some((item) => sameItem(item, currentItem()))}
                    onClick={() => setBattery((current) => [...current, currentItem()])}
                    className={ACTION_BUTTON}
                  >
                    <Plus size={13} /> Añadir {benchmarkSuiteLabel(appName, suiteName)}
                  </button>
                </div>
                {battery.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {battery.map((item, index) => (
                      <span key={`${item.app}/${item.suite}/${index}`} className="inline-flex items-center gap-1 rounded-full border border-primary/40 bg-primary/10 px-2 py-0.5 font-mono text-xs text-primary">
                        {index + 1}. {benchmarkSuiteLabel(item.app, item.suite)}{item.suite_args?.length ? ` ${item.suite_args.join(" ")}` : ""}
                        <button type="button" aria-label={`Quitar ${item.app}/${item.suite}`} onClick={() => setBattery((current) => current.filter((_, i) => i !== index))} className="text-primary/70 hover:text-primary">×</button>
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <button type="button" onClick={() => void createRun()} disabled={creating || loading || models.length === 0 || !providerReady} className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground disabled:opacity-50">
                {creating ? <Loader2 size={15} className="animate-spin" /> : <Play size={15} />}
                {!providerReady ? "Selecciona un proveedor" : models.length === 0 ? "Selecciona modelos" : battery.length > 1 ? `Encolar batería: ${battery.length} pruebas × ${models.length} modelo${models.length === 1 ? "" : "s"}` : `Encolar ${models.length} modelo${models.length === 1 ? "" : "s"}`}
              </button>
            </div>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-border bg-card">
        <div className="flex items-center gap-2 border-b border-border px-4 py-3"><CalendarDays size={16} className="text-primary" /><div><h2 className="font-medium">Planes y horarios</h2><p className="text-xs text-muted-foreground">Las plantillas desactivadas se conservan sin lanzarse solas.</p></div></div>
        {schedules.length === 0 ? <p className="p-6 text-center text-sm text-muted-foreground">Todavía no hay planes guardados.</p> : <div className="grid gap-3 p-4 lg:grid-cols-2">{schedules.map((schedule) => (
          <article key={schedule.id} className="rounded-lg border border-border bg-background p-3">
            <div className="flex items-start justify-between gap-3"><div><h3 className="font-medium">{schedule.name}</h3><p className="text-xs text-muted-foreground">{benchmarkSuiteLabel(schedule.app, schedule.suite)} · {schedule.models.length} modelo{schedule.models.length === 1 ? "" : "s"}{schedule.cloud ? " · en pod propio" : schedule.node ? ` · en ${schedule.node}` : ""}</p></div><button type="button" disabled={busyId === schedule.id} onClick={() => void updateSchedule(schedule, { enabled: !schedule.enabled })} className={`rounded-full border px-2 py-1 text-xs ${schedule.enabled ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400" : "border-border text-muted-foreground"}`}>{schedule.enabled ? "Activo" : "Plantilla"}</button></div>
            <div className="mt-3 grid grid-cols-2 gap-2 text-xs text-muted-foreground"><div><span className="block">Próxima</span><strong className="font-normal text-foreground">{schedule.nextRunAt ? formatDate(schedule.nextRunAt) : "No programada"}</strong></div><div><span className="block">Última</span><strong className="font-normal text-foreground">{formatDate(schedule.lastRunAt)}</strong></div><div><span className="block">Horario</span><strong className="font-normal text-foreground">{schedule.weekdays.map((day) => WEEKDAYS[day]).join(" ")} · {schedule.timeOfDay}</strong></div><div><span className="block">Zona</span><strong className="font-normal text-foreground">{schedule.timezone}</strong></div></div>
            <div className="mt-3 flex flex-wrap gap-2"><button type="button" onClick={() => void runSchedule(schedule)} disabled={busyId === schedule.id} className={ACTION_BUTTON}><Play size={12} /> Ejecutar ahora</button><button type="button" onClick={() => editSchedule(schedule)} className={ACTION_BUTTON}>Editar</button><button type="button" onClick={() => void removeSchedule(schedule)} disabled={busyId === schedule.id} className={`${ACTION_BUTTON} text-destructive`}><Trash2 size={12} /> Eliminar</button></div>
          </article>
        ))}</div>}
      </section>
      </>}

      {view === "runs" && (
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div><h2 className="font-medium">Ejecuciones</h2><p className="text-xs text-muted-foreground">{visibleRuns.length} de {runs.length}</p></div>
          <div className="flex flex-1 flex-wrap justify-end gap-2">
            <div className="relative min-w-52"><Search size={13} className="absolute left-2.5 top-2.5 text-muted-foreground" /><input value={runSearch} onChange={(event) => setRunSearch(event.target.value)} placeholder="Modelo, suite o revisión…" className="w-full rounded-md border border-border bg-background py-2 pl-8 pr-2 text-xs" /></div>
            <select value={appFilter} onChange={(event) => setAppFilter(event.target.value)} className="rounded-md border border-border bg-background px-2 py-2 text-xs"><option value="all">Todas las baterías</option>{catalog.map((app) => <option key={app.app} value={app.app}>{app.app}</option>)}</select>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value as typeof statusFilter)} className="rounded-md border border-border bg-background px-2 py-2 text-xs"><option value="all">Todos los estados</option>{Object.entries(STATUS_LABEL).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select>
          </div>
        </div>

        {!loading && visibleRuns.length === 0 && <div className="rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">{runs.length === 0 ? "No hay benchmarks todavía." : "Ninguna ejecución coincide con los filtros."}</div>}
        <CaptureStrip summary={captures.summary} onChange={captures.reload} />
        {visibleRuns.length > 0 && <BenchmarkRunsList runs={visibleRuns} history={runs} renderRun={(run) => (
          <RunCard run={run} history={runs} busy={busyId === run.id} log={logs[run.id]} logOpen={openLogs.has(run.id)}
            extra={<RunCaptures run={run} summary={captures.summary} onChange={captures.reload} />}
            onPause={() => void control(run, "pause")} onResume={() => void control(run, "resume")} onCancel={() => void control(run, "cancel")}
            onRetry={() => void retry(run)} onRerun={() => void rerun(run)} onBaseline={() => void setBaseline(run)} onToggleLog={() => toggleLog(run.id)} onRefreshLog={() => void loadLog(run.id, false)} />
        )} />}
      </section>
      )}
    </div>
  )
}

function SummaryCard({ icon, label, value, tone }: { icon: ReactNode; label: string; value: number; tone: "sky" | "emerald" | "red" | "amber" }) {
  const colors = { sky: "text-sky-400 bg-sky-500/10", emerald: "text-emerald-400 bg-emerald-500/10", red: "text-red-400 bg-red-500/10", amber: "text-amber-400 bg-amber-500/10" }
  return <div className="flex items-center gap-3 rounded-xl border border-border bg-card p-3"><span className={`rounded-lg p-2 ${colors[tone]}`}>{icon}</span><div><p className="text-xl font-semibold tabular-nums">{value}</p><p className="text-xs text-muted-foreground">{label}</p></div></div>
}

function RunCard({ run, history, busy, log, logOpen, extra, onPause, onResume, onCancel, onRetry, onRerun, onBaseline, onToggleLog, onRefreshLog }: {
  run: BenchmarkRun; history: BenchmarkRun[]; busy: boolean; log?: string[]; logOpen: boolean; extra?: ReactNode; onPause: () => void; onResume: () => void;
  onCancel: () => void; onRetry: () => void; onRerun: () => void; onBaseline: () => void; onToggleLog: () => void; onRefreshLog: () => void
}) {
  const progress = run.models.length > 0 ? Math.round((run.currentModelIndex / run.models.length) * 100) : 0
  const terminal = ["completed", "failed", "cancelled"].includes(run.status)
  const testProgress = run.testProgress
  const testPercent = testProgress
    ? Math.round((testProgress.completed / testProgress.total) * 100)
    : null
  const showTestProgress = Boolean(run.currentModel) && !["completed", "cancelled"].includes(run.status)
  const remaining = estimateBenchmarkRemaining(history, run)
  const copyLog = async () => {
    try {
      await navigator.clipboard.writeText((log ?? []).join("\n"))
      toast.success("Log copiado")
    } catch {
      toast.error("El navegador no permitió copiar el log")
    }
  }

  return (
    <article className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="font-medium">{run.app} <span className="text-muted-foreground">·</span> {run.suite}</h3>
              <span className={`rounded border px-2 py-0.5 text-xs ${statusClass(run.status)}`}>{STATUS_LABEL[run.status]}</span>
              {run.node && <span className="inline-flex items-center gap-1 rounded border border-violet-500/40 bg-violet-500/10 px-2 py-0.5 text-xs text-violet-300" title="Medido en este nodo de la federación"><Server size={11} /> {run.node}</span>}
              {run.isBaseline && <span className="inline-flex items-center gap-1 text-xs text-amber-400"><Star size={12} className="fill-current" /> Referencia</span>}
              {run.batchId && <span className="inline-flex items-center gap-1 rounded border border-border px-2 py-0.5 text-xs text-muted-foreground" title={`Batería ${run.batchId}: pedida junto a otras pruebas`}><ListChecks size={11} /> Batería</span>}
              {run.cloud && <span className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-xs text-sky-300" title={`GPUs: ${run.cloud.gpu_type_ids.join(" → ")}${run.cloud.terminate_after ? " · se apaga al terminar" : ""}`}><Server size={11} /> Pod propio{run.cloud.terminate_after ? " · se apaga al terminar" : ""}</span>}
              {run.sampling === "recommended" && <span className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-0.5 text-xs text-sky-300" title="Medido con el muestreo de la ficha del fabricante">Muestreo del fabricante</span>}
              {run.scoringIssue && <span className="inline-flex items-center gap-1 rounded border border-destructive/40 bg-destructive/10 px-2 py-0.5 text-xs text-destructive" title={run.scoringIssue.reason}><AlertTriangle size={11} /> Nota no válida (antes de {run.scoringIssue.fixedIn})</span>}
              {run.contaminatedAttempts > 0 && <span className="inline-flex items-center gap-1 text-xs text-amber-400"><AlertTriangle size={12} /> {run.contaminatedAttempts} descartado{run.contaminatedAttempts === 1 ? "" : "s"}</span>}
            </div>
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span>{formatDate(run.createdAt)}</span><span className="inline-flex items-center gap-1"><Clock3 size={11} /> {formatDuration(run.startedAt, run.finishedAt)}</span>
              <span>revisión <code>{run.revision.slice(0, 12)}</code></span>{run.scheduleId && <span className="inline-flex items-center gap-1"><CalendarDays size={11} /> plan</span>}<span className="font-mono" title={run.id}>{run.id.slice(0, 8)}</span>
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-end gap-2">
            {run.status === "paused" ? <button type="button" onClick={onResume} disabled={busy} className={ACTION_BUTTON}><Play size={13} /> Reanudar</button>
              : ACTIVE_STATUSES.includes(run.status) && run.status !== "cancelling" ? <button type="button" onClick={onPause} disabled={busy} className={ACTION_BUTTON}><Pause size={13} /> Pausar</button> : null}
            {ACTIVE_STATUSES.includes(run.status) && run.status !== "cancelling" && <button type="button" onClick={onCancel} disabled={busy} className={`${ACTION_BUTTON} text-destructive`}><Ban size={13} /> Cancelar</button>}
            {run.status === "failed" && <button type="button" onClick={onRetry} disabled={busy} className={ACTION_BUTTON}><RotateCcw size={13} /> Reintentar modelo</button>}
            {run.status === "completed" && !run.isBaseline && <button type="button" onClick={onBaseline} disabled={busy} className={ACTION_BUTTON}><Star size={13} /> Usar como referencia</button>}
            {terminal && <button type="button" onClick={onRerun} disabled={busy} className={ACTION_BUTTON}><RotateCcw size={13} /> Repetir todo</button>}
            {run.attempts.length > 0 && <button type="button" onClick={onToggleLog} className={ACTION_BUTTON}><Terminal size={13} /> {logOpen ? "Ocultar log" : "Log"}</button>}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs"><span className="font-medium">Progreso total</span><span className="text-muted-foreground">{run.currentModelIndex}/{run.models.length} modelos aceptados · {progress}%{remaining && remaining.totalSeconds > 0 ? ` · ≈ ${formatEstimatedDuration(remaining.totalSeconds)} restantes` : ""}</span></div>
        <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-muted" role="progressbar" aria-label="Progreso total" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><div className={`h-full transition-all ${run.status === "failed" ? "bg-destructive" : "bg-primary"}`} style={{ width: `${progress}%` }} /></div>
        <div className="mt-2 text-right text-xs text-muted-foreground"><span className="font-mono">{run.currentModel ? `Ahora: ${run.currentModel}` : run.models.join(", ")}</span></div>

        {showTestProgress && <div className="mt-3 rounded-lg border border-border bg-background/60 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs"><span className="font-medium">Progreso de la prueba actual</span><span className="font-mono text-muted-foreground">{run.currentModel}</span></div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-muted" role="progressbar" aria-label="Progreso de la prueba actual" aria-valuemin={0} aria-valuemax={testProgress?.total} aria-valuenow={testProgress?.completed}>
            {testProgress
              ? <div className="h-full bg-sky-400 transition-all duration-500" style={{ width: `${testPercent}%` }} />
              : <div className="h-full w-2/5 animate-pulse rounded-full bg-sky-400/50" />}
          </div>
          <div className="mt-1.5 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
            <span>{testProgress ? `${testProgress.completed}/${testProgress.total} ${testProgress.unit} · ${testPercent}%` : "Esperando progreso estructurado del runner"}</span>
            <span>{testProgress ? TEST_STAGE_LABEL[testProgress.stage] ?? testProgress.stage : PHASE_LABEL[run.phase] ?? run.phase}{remaining?.currentSeconds !== null && remaining?.currentSeconds !== undefined ? ` · ≈ ${formatEstimatedDuration(remaining.currentSeconds)} restantes` : ""}</span>
          </div>
        </div>}
        {run.phase && <div className="mt-2 inline-flex items-center gap-1.5 rounded-full bg-sky-500/10 px-2 py-1 text-xs text-sky-300"><Loader2 size={11} className={ACTIVE_STATUSES.includes(run.status) && run.status !== "paused" ? "animate-spin" : ""} />{PHASE_LABEL[run.phase] ?? run.phase}</div>}

        {Object.keys(run.result).length > 0 && <BenchmarkResults run={run} />}
        <ExecutionEnvironment attempt={[...run.attempts].reverse().find((attempt) => Object.keys(attempt.environment ?? {}).length > 0)} />
        {extra}

        {run.pauseReason && <div className="mt-3 flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-300"><Activity size={14} className="mt-0.5 shrink-0" />{run.pauseReason === "external_traffic" ? "Pausado por tráfico externo. Se reanudará automáticamente cuando el servidor quede libre." : "Pausado manualmente. Usa Reanudar cuando quieras continuar."}</div>}
        {run.scoringIssue && <div className="mt-3 flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive"><AlertTriangle size={14} className="mt-0.5 shrink-0" />{run.scoringIssue.reason} No cuenta en el ranking.</div>}
        {run.error && <div className="mt-3 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">{run.error}</div>}
        {run.attempts.length > 0 && <Attempts attempts={run.attempts} />}
        {run.attempts.length > 0 && !run.providerId && run.app !== "api" && <BenchmarkDiagnoses run={run} />}
      </div>

      {logOpen && <div className="border-t border-border bg-black/40"><div className="flex items-center justify-between px-3 py-2"><span className="text-xs font-medium text-zinc-300">Salida del último intento</span><div className="flex gap-1"><button type="button" onClick={onRefreshLog} className="rounded p-1.5 text-zinc-400 hover:bg-white/10" title="Actualizar log"><RefreshCw size={13} /></button><button type="button" onClick={() => void copyLog()} className="rounded p-1.5 text-zinc-400 hover:bg-white/10" title="Copiar log"><Copy size={13} /></button></div></div><pre className="max-h-96 overflow-auto border-t border-white/10 p-3 text-[11px] leading-relaxed text-zinc-300">{log?.join("\n") || "Sin salida todavía"}</pre></div>}
    </article>
  )
}

function Attempts({ attempts }: { attempts: BenchmarkAttempt[] }) {
  return (
    <details className="mt-3 rounded-lg border border-border px-3 py-2 text-xs">
      <summary className="flex cursor-pointer list-none items-center justify-between text-muted-foreground"><span className="inline-flex items-center gap-1.5"><Clipboard size={13} /> Historial de intentos ({attempts.length})</span><ChevronDown size={13} /></summary>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[760px] text-left"><thead className="text-muted-foreground"><tr><th className="py-2">Modelo</th><th>Intento</th><th>Estado</th><th>Duración</th><th>GPU</th><th>Peticiones</th><th>Tráfico externo</th><th>Error</th></tr></thead>
          <tbody>{[...attempts].reverse().map((attempt) => {
            const gpus = attempt.environment?.hardware?.gpus ?? []
            return <tr key={attempt.id} className="border-t border-border/60"><td className="py-2 font-mono">{attempt.model}</td><td>#{attempt.attemptNumber}</td><td className={attempt.status === "completed" ? "text-emerald-400" : attempt.status === "failed" ? "text-destructive" : attempt.status === "interrupted" || attempt.status === "contaminated" ? "text-amber-400" : ""}>{ATTEMPT_LABEL[attempt.status]}{attempt.scoringIssue && <span className="ml-1 text-amber-400" title={attempt.scoringIssue.reason}>· nota no válida</span>}</td><td>{formatDuration(attempt.startedAt, attempt.finishedAt)}</td><td>{gpus.length ? gpus.map((gpu) => `#${gpu.index}`).join(" + ") : "—"}</td><td>{attempt.environment?.requests?.count ?? "—"}</td><td>{attempt.externalRequests.length || "—"}</td><td className="max-w-72 truncate text-muted-foreground" title={attempt.error ?? undefined}>{attempt.error ?? "—"}</td></tr>
          })}</tbody>
        </table>
      </div>
    </details>
  )
}

function ExecutionEnvironment({ attempt }: { attempt?: BenchmarkAttempt }) {
  if (!attempt) return null
  const environment = attempt.environment
  const software = environment.software ?? {}
  const benchmark = environment.benchmark ?? {}
  const model = environment.model ?? {}
  const hardware = environment.hardware ?? {}
  const requests = environment.requests ?? {}
  const gpus = hardware.gpus ?? []
  return (
    <details className="mt-3 rounded-lg border border-border bg-muted/20 px-3 py-2 text-xs">
      <summary className="flex cursor-pointer list-none items-center justify-between text-muted-foreground"><span className="inline-flex items-center gap-1.5"><Cpu size={13} /> Entorno reproducible · intento #{attempt.attemptNumber}</span><ChevronDown size={13} /></summary>
      <div className="mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <EnvironmentBlock icon={<GitCommit size={13} />} title="Versiones" lines={[
          software.ocabra ? `oCabra ${software.ocabra}` : null,
          software.scorer ? `Scorer ${software.scorer}` : null,
          software.python ? `Python ${software.python}` : null,
          ...(software.backends ?? []).map(backendVersionLabel),
          attempt.benchmarkVersion ? `Versión del benchmark ${attempt.benchmarkVersion}` : null,
          benchmark.commit ? `Commit ${benchmark.commit.slice(0, 12)}` : null,
        ]} />
        <EnvironmentBlock icon={<Cpu size={13} />} title="Modelo" lines={[
          model.profile ?? attempt.model,
          ...(model.backends ?? []).map((backend) => `Backend ${backend}`),
          ...(model.runtimePresets ?? []).map((preset) => `Preset ${preset}`),
          ...(model.effectiveContexts ?? []).map((context) => `Contexto ${context.toLocaleString()}`),
          ...weightsLines(model.snapshot?.weights),
          ...placementLines(model.snapshot?.placement),
        ]} />
        <EnvironmentBlock icon={<Server size={13} />} title="Hardware" lines={[
          ...gpus.map((gpu) => `GPU ${gpu.index}: ${gpu.name ?? "desconocida"}${gpu.totalVramMb ? ` · ${(gpu.totalVramMb / 1024).toFixed(0)} GB` : ""}${"inferred" in gpu && gpu.inferred ? " (deducida: el nodo tiene una sola)" : ""}`),
          ...(hardware.nodes ?? []).map((node) => `Nodo ${node}`),
          environment.node?.ocabra ? `oCabra del nodo ${environment.node.ocabra}${environment.node.ocabraAtEnd && environment.node.ocabraAtEnd !== environment.node.ocabra ? ` → ${environment.node.ocabraAtEnd} al terminar` : ""}` : null,
          environment.node?.cuda?.driver_cuda ? `CUDA del driver ${environment.node.cuda.driver_cuda}${environment.node.cuda.ok === false ? " (con errores)" : ""}` : null,
          environment.node?.cloud ? `Pod ${environment.node.cloud.provider ?? ""} ${environment.node.cloud.gpuCount ?? 1}× ${environment.node.cloud.gpuTypeId ?? "?"} · ${environment.node.cloud.cloudType ?? ""}${environment.node.cloud.costPerHr ? ` · ${environment.node.cloud.costPerHr.toFixed(2)} $/h` : ""}` : null,
          environment.node?.cloud?.image ? `Imagen ${environment.node.cloud.image}` : null,
          podReadinessParts(environment.node?.cloud?.readiness).length ? `Pod: ${podReadinessParts(environment.node?.cloud?.readiness).join(" · ")}` : null,
          hardware.source === "hub" ? "Backend y GPU sin confirmar por el nodo" : null,
          hardware.nodeTrafficVerified === false ? "Tráfico propio del nodo sin comprobar" : null,
          hardware.auxiliaryNodes?.length ? `Auxiliares de la suite en ${hardware.auxiliaryNodes.join(", ")}` : null,
          ...machineLines(model.snapshot?.machine, gpus.map((gpu) => gpu.index)),
        ]} />
        <EnvironmentBlock icon={<Activity size={13} />} title="Carga medida" lines={[
          `${requests.count ?? 0} peticiones`,
          requests.inputTokens != null ? `${requests.inputTokens.toLocaleString()} tokens entrada` : null,
          requests.outputTokens != null ? `${requests.outputTokens.toLocaleString()} tokens salida` : null,
          requests.tokenCoverage != null && requests.tokenCoverage < (requests.count ?? 0) ? `Tokens completos en ${requests.tokenCoverage}/${requests.count} peticiones` : null,
          requests.elapsedMs != null ? `${(requests.elapsedMs / 1000).toFixed(1)} s de ejecución` : null,
          requests.requestTimeMs != null ? `${(requests.requestTimeMs / 1000).toFixed(1)} s acumulados de petición` : null,
          requests.computeTimeMs != null ? `${(requests.computeTimeMs / 1000).toFixed(1)} s de prefill + generación` : null,
          requests.gpuEnergyWh != null ? `${requests.gpuEnergyWh.toFixed(1)} Wh estimados de GPU` : null,
          ...Object.entries(requests.reasoningEffortDowngrades ?? {}).map(([change, count]) => `Razonamiento ${change} en ${count} peticiones (el proveedor no admite el pedido)`),
          requests.errors ? `${requests.errors} errores` : "Sin errores HTTP",
        ]} />
      </div>
    </details>
  )
}

function gib(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`
}

function weightsLines(weights?: BenchmarkWeights | null): Array<string | null> {
  if (!weights) return []
  const main = [weights.quantization, weights.sizeLabel, weights.architecture, weights.sizeBytes ? gib(weights.sizeBytes) : null].filter(Boolean).join(" · ")
  return [
    main ? `Pesos ${main}` : null,
    weights.draft?.quantization ? `Borrador MTP ${weights.draft.quantization}${weights.draft.sizeBytes ? ` · ${gib(weights.draft.sizeBytes)}` : ""}` : null,
    weights.mmproj?.quantization ? `Proyector de visión ${weights.mmproj.quantization}` : null,
  ]
}

function placementLines(placement?: NonNullable<NonNullable<BenchmarkAttempt["environment"]["model"]>["snapshot"]>["placement"]): Array<string | null> {
  if (!placement) return []
  const vram = Object.entries(placement.vramByGpuMb ?? {}).map(([gpu, mb]) => `GPU ${gpu} ${(mb / 1024).toFixed(1)} GB`).join(" + ")
  return [
    vram ? `VRAM medida ${vram}` : null,
    placement.hostRamMb ? `RAM del host ${(placement.hostRamMb / 1024).toFixed(1)} GB` : null,
    placement.activePreset ? `Peldaño activo ${placement.activePreset}` : null,
  ]
}

function machineLines(machine: BenchmarkMachine | null | undefined, used: number[]): Array<string | null> {
  if (!machine) return []
  const gpus = (machine.gpus ?? []).filter((gpu) => used.length === 0 || used.includes(gpu.index))
  return [
    machine.driverVersion ? `Driver ${machine.driverVersion}${machine.cudaDriverVersion ? ` · CUDA ${machine.cudaDriverVersion}` : ""}` : null,
    ...gpus.map((gpu) => {
      const power = gpu.powerLimitW ? `${Math.round(gpu.powerLimitW)} W${gpu.powerDefaultLimitW && Math.abs(gpu.powerLimitW - gpu.powerDefaultLimitW) >= 1 ? ` (fábrica ${Math.round(gpu.powerDefaultLimitW)} W)` : ""}` : null
      const clocks = gpu.maxSmClockMhz ? `${gpu.maxSmClockMhz}/${gpu.maxMemClockMhz ?? "?"} MHz` : null
      const pcie = gpu.pcieMaxGen ? `PCIe ${gpu.pcieMaxGen}.0 x${gpu.pcieWidth ?? gpu.pcieMaxWidth ?? "?"}` : null
      return `GPU ${gpu.index}: ${[power, clocks, pcie].filter(Boolean).join(" · ")}`
    }),
    machine.host?.cpuModel ? `CPU ${machine.host.cpuModel}${machine.host.cpuCores ? ` · ${machine.host.cpuCores} núcleos` : ""}` : null,
    machine.host?.ramTotalMb ? `RAM ${(machine.host.ramTotalMb / 1024).toFixed(0)} GB` : null,
  ]
}

function EnvironmentBlock({ icon, title, lines }: { icon: ReactNode; title: string; lines: Array<string | null> }) {
  const visible = lines.filter((line): line is string => Boolean(line))
  return <div><p className="mb-1 inline-flex items-center gap-1 font-medium">{icon}{title}</p>{visible.length > 0 ? visible.map((line) => <p key={line} className="truncate text-muted-foreground" title={line}>{line}</p>) : <p className="text-muted-foreground">Sin datos</p>}</div>
}
