import { lazy, Suspense, useEffect, useState } from "react"
import { Link as RouterLink, useSearchParams } from "react-router"
import * as Tabs from "@radix-ui/react-tabs"
import {
  Settings as SettingsIcon,
  Cpu,
  Server,
  HardDrive,
  Sparkles,
  GitBranch,
  Bot,
  Plug,
  ArrowRightLeft,
  ListOrdered,
} from "lucide-react"
import { toast } from "sonner"
import { SkeletonList } from "@/components/common/Skeleton"
import { api } from "@/api/client"
import { PrivacySettings } from "@/components/settings/PrivacySettings"
import { ApiAccessSettings } from "@/components/settings/ApiAccessSettings"
import { GenerationServicesSettings } from "@/components/settings/GenerationServicesSettings"
import { GeneralSettings } from "@/components/settings/GeneralSettings"
import { RealtimeMusicLibrary } from "@/components/settings/RealtimeMusicLibrary"
import { GlobalSchedules } from "@/components/settings/GlobalSchedules"
import { GPUSettings } from "@/components/settings/GPUSettings"
import { MultiGpuLoadSettings } from "@/components/settings/MultiGpuLoadSettings"
import { ConfigOverrides } from "@/components/settings/ConfigOverrides"
import { PrioritiesSettings } from "@/components/settings/PrioritiesSettings"
import { RoutingSettings } from "@/components/settings/RoutingSettings"
import { StorageSettings } from "@/components/settings/StorageSettings"
import { SelfUpdateSettings } from "@/components/settings/SelfUpdateSettings"
import { useAuthStore } from "@/stores/authStore"
import { getRemoteNode } from "@/lib/remoteNode"
import type { GPUState, LocalModel, ServerConfig } from "@/types"

// Whole pages that live here as tabs since 2026-11-30 (they had their own
// menu entries); loaded only when their tab is opened.
const Agents = lazy(() => import("@/pages/Agents").then((m) => ({ default: m.Agents })))
const MCPServers = lazy(() => import("@/pages/MCPServers").then((m) => ({ default: m.MCPServers })))
const OpenAICompat = lazy(() => import("@/pages/OpenAICompat").then((m) => ({ default: m.OpenAICompat })))

const TABS = [
  "general",
  "gpus",
  "backends",
  "storage",
  "generation",
  "routing",
  "priorities",
  "agents",
  "mcp",
  "openai-compat",
] as const
type SettingsTab = (typeof TABS)[number]
const MANAGER_TABS: SettingsTab[] = ["agents", "mcp", "openai-compat"]

const EMPTY_CONFIG: ServerConfig = {
  defaultGpuIndex: 0,
  idleTimeoutSeconds: 300,
  idleEvictionCheckIntervalSeconds: 15,
  modelLoadWaitTimeoutSeconds: 720,
  pressureEvictionDrainTimeoutSeconds: 60,
  evictionFollowupGraceSeconds: 4,
  evictionFollowupMaxChainSeconds: 60,
  pinReloadPollIntervalSeconds: 120,
  vramBufferMb: 512,
  vramPressureThresholdPct: 85,
  maxInflightPerModel: 32,
  openaiAudioMaxPartSizeMb: 256,
  whisperStartupTimeoutSeconds: 300,
  logLevel: "info",
  energyCostEurKwh: 0,
  modelsDir: "/models",
  downloadDir: "/models/downloads",
  maxTemperatureC: 88,
  llamaCppMultiGpuReserveMb: {},
  llamaCppReturnToInitialSeconds: 120,
  gpuThrottleEnabled: false,
  gpuThrottlePowerReductionPct: 20,
  gpuThrottleCooldownS: 300,
  gpuThrottleRecoveryMarginC: 5,
  vllmGpuMemoryUtilization: 0.85,
  vllmMaxNumSeqs: 16,
  vllmMaxNumBatchedTokens: 8192,
  vllmEnablePrefixCaching: true,
  vllmEnforceEager: true,
  sglangMemFractionStatic: 0.9,
  sglangContextLength: null,
  sglangDisableRadixCache: false,
  llamaCppGpuLayers: 0,
  llamaCppCtxSize: 4096,
  llamaCppFlashAttn: false,
  bitnetGpuLayers: 0,
  bitnetCtxSize: 4096,
  bitnetFlashAttn: false,
  diffusersTorchDtype: "auto",
  diffusersOffloadMode: "none",
  diffusersEnableTorchCompile: false,
  diffusersEnableXformers: false,
  diffusersAllowTf32: true,
  tensorrtLlmEnabled: false,
  tensorrtLlmMaxBatchSize: null,
  tensorrtLlmContextLength: null,
  globalSchedules: [],
  requireApiKeyOpenai: true,
  requireApiKeyOllama: true,
  newUserGroupNames: ["default", "Makers"],
  defaultReasoningEffort: "medium",
  realtimeDefaultSttModel: "",
  realtimeDefaultTtsModel: "",
  realtimeDefaultReasoningEffort: "low",
  realtimeThinkingAudio: "off",
  realtimeThinkingPhrases: ["Déjame pensar…", "Sigo pensando…", "Ya casi lo tengo…"],
  realtimeThinkingPhraseIntervalS: 8,
  realtimeAnswerCue: "chime",
  realtimeTtsCache: false,
  realtimeTtsSpeed: 1,
  realtimeThinkingSound: "music",
  federationEnabled: false,
  federationNodeName: "",
  federationAcceptJoinRequests: false,
  privacyMode: "functional",
  openaiFilesRetentionHours: 168,
  batchPriorityEnabled: true,
  batchPreemptMode: "conditional",
  batchPreemptMinElapsedS: 300,
  batchPreemptGraceS: 10,
  batchFreeSlotsPct: 1,
  batchResumeCooldownSlotsS: 120,
  batchResumeCooldownEvictionS: 300,
  batchInterJobCooldownS: 0,
  trellis2IdleUnloadSeconds: 300,
  trellis2GenerationGracePeriodS: 120,
  trellis2PreferredGpu: 1,
  comfyuiIdleUnloadSeconds: 600,
  comfyuiGenerationGracePeriodS: 120,
  comfyuiPreferredGpu: 1,
  a1111IdleUnloadSeconds: 600,
  a1111GenerationGracePeriodS: 120,
  a1111PreferredGpu: 1,
  acestepIdleUnloadSeconds: 1800,
  acestepGenerationGracePeriodS: 180,
  acestepPreferredGpu: 1,
  unslothIdleUnloadSeconds: 0,
  unslothGenerationGracePeriodS: -1,
  unslothPreferredGpu: 1,
  generationGpuUtilThresholdPct: 50,
}

const TAB_TRIGGER =
  "inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-t-md transition-colors text-muted-foreground hover:text-foreground data-[state=active]:text-foreground data-[state=active]:border-b-2 data-[state=active]:border-primary data-[state=active]:bg-transparent"

/** On a remote node only what that node manages for its models: agents, MCP
 *  servers and the OpenAI compatibility pins. Server settings stay local. */
function RemoteSettings() {
  const [searchParams, setSearchParams] = useSearchParams()
  const isManager = useAuthStore((s) => s.hasRole("model_manager"))
  const requested = searchParams.get("tab") as SettingsTab | null
  const tab: SettingsTab = requested && MANAGER_TABS.includes(requested) ? requested : "agents"
  if (!isManager) {
    return (
      <p className="mt-6 text-sm text-muted-foreground">
        Los ajustes del servidor no están disponibles en un nodo remoto.
      </p>
    )
  }
  return (
    <div className="space-y-4 pb-6">
      <div>
        <h1 className="text-2xl font-semibold">Settings</h1>
        <p className="text-muted-foreground">
          Nodo remoto: agentes, servidores MCP y compatibilidad OpenAI de ese servidor. El resto de
          ajustes los decide cada servidor.
        </p>
      </div>
      <Tabs.Root value={tab} onValueChange={(next) => setSearchParams({ tab: next }, { replace: true })}>
        <Tabs.List className="mb-4 flex gap-1 border-b border-border">
          <Tabs.Trigger value="agents" className={TAB_TRIGGER}>
            <Bot size={14} />
            Agents
          </Tabs.Trigger>
          <Tabs.Trigger value="mcp" className={TAB_TRIGGER}>
            <Plug size={14} />
            MCP Servers
          </Tabs.Trigger>
          <Tabs.Trigger value="openai-compat" className={TAB_TRIGGER}>
            <ArrowRightLeft size={14} />
            OpenAI Compat
          </Tabs.Trigger>
        </Tabs.List>
        <Suspense fallback={<SkeletonList count={3} className="h-24" />}>
          <Tabs.Content value="agents">{tab === "agents" && <Agents />}</Tabs.Content>
          <Tabs.Content value="mcp">{tab === "mcp" && <MCPServers />}</Tabs.Content>
          <Tabs.Content value="openai-compat">{tab === "openai-compat" && <OpenAICompat />}</Tabs.Content>
        </Suspense>
      </Tabs.Root>
    </div>
  )
}

export function Settings() {
  const remote = getRemoteNode()
  // A node that lets us configure its system shows all its settings; any
  // other, only what is managed per model (agents, MCP, OpenAI pins).
  if (remote && !remote.access?.system) return <RemoteSettings />
  return <LocalSettings />
}

function LocalSettings() {
  const [searchParams, setSearchParams] = useSearchParams()
  const isManager = useAuthStore((s) => s.hasRole("model_manager"))
  const requested = searchParams.get("tab") as SettingsTab | null
  const tab: SettingsTab =
    requested && TABS.includes(requested) && (isManager || !MANAGER_TABS.includes(requested))
      ? requested
      : "general"
  const setTab = (next: string) =>
    setSearchParams(next === "general" ? {} : { tab: next }, { replace: true })
  const [loading, setLoading] = useState(true)
  const [config, setConfig] = useState<ServerConfig>(EMPTY_CONFIG)
  const [musicTracks, setMusicTracks] = useState<string[]>([])
  const [gpus, setGpus] = useState<GPUState[]>([])
  const [localModels, setLocalModels] = useState<LocalModel[]>([])

  useEffect(() => {
    let active = true

    // Fast data (config + GPUs) gates the initial render. The local-model scan
    // can take 15-25s (disk walk + GGUF header reads) so it must NOT block the
    // page — load it separately and let its section populate when ready.
    const load = async () => {
      try {
        const [configData, gpusData] = await Promise.all([
          api.config.get(),
          api.gpus.list(),
        ])
        if (!active) return
        setConfig(configData)
        setGpus(gpusData)
      } catch (err) {
        if (active) toast.error(err instanceof Error ? err.message : "No se pudo cargar settings")
      } finally {
        if (active) setLoading(false)
      }
    }

    const loadLocalModels = async () => {
      try {
        const localData = await api.registry.listLocal()
        if (active) setLocalModels(localData)
      } catch {
        /* non-blocking: the local-models section just stays empty */
      }
    }

    void load()
    void loadLocalModels()
    const timer = window.setInterval(() => {
      void load()
      // Local models change rarely; the backend serves a cached result
      // (stale-while-revalidate) so this stays cheap.
      void loadLocalModels()
    }, 30_000)

    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const savePatch = async (patch: Partial<ServerConfig>) => {
    try {
      const next = await api.config.patch(patch)
      setConfig((prev) => ({ ...prev, ...next, ...patch }))
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo guardar")
      throw err
    }
  }

  return (
    <div className="space-y-4 pb-6">
      <div>
        <h1 className="text-2xl font-semibold">Settings</h1>
        <p className="text-muted-foreground">
          Configuración general, GPUs, almacenamiento, routing, agentes, servidores MCP y compatibilidad OpenAI.
        </p>
      </div>

      {loading ? (
        <SkeletonList count={5} className="h-40" />
      ) : (
        <Tabs.Root value={tab} onValueChange={setTab}>
          <Tabs.List className="flex gap-1 border-b border-border mb-4 overflow-x-auto flex-nowrap whitespace-nowrap">
            <Tabs.Trigger value="general" className={TAB_TRIGGER}>
              <SettingsIcon size={14} />
              General
            </Tabs.Trigger>
            <Tabs.Trigger value="gpus" className={TAB_TRIGGER}>
              <Cpu size={14} />
              GPUs
            </Tabs.Trigger>
            <Tabs.Trigger value="backends" className={TAB_TRIGGER}>
              <Server size={14} />
              Backends
            </Tabs.Trigger>
            <Tabs.Trigger value="storage" className={TAB_TRIGGER}>
              <HardDrive size={14} />
              Almacenamiento
            </Tabs.Trigger>
            <Tabs.Trigger value="generation" className={TAB_TRIGGER}>
              <Sparkles size={14} />
              Generación
            </Tabs.Trigger>
            <Tabs.Trigger value="routing" className={TAB_TRIGGER}>
              <GitBranch size={14} />
              Routing
            </Tabs.Trigger>
            <Tabs.Trigger value="priorities" className={TAB_TRIGGER}>
              <ListOrdered size={14} />
              Prioridades
            </Tabs.Trigger>
            {isManager && (
              <>
                <Tabs.Trigger value="agents" className={TAB_TRIGGER}>
                  <Bot size={14} />
                  Agents
                </Tabs.Trigger>
                <Tabs.Trigger value="mcp" className={TAB_TRIGGER}>
                  <Plug size={14} />
                  MCP Servers
                </Tabs.Trigger>
                <Tabs.Trigger value="openai-compat" className={TAB_TRIGGER}>
                  <ArrowRightLeft size={14} />
                  OpenAI Compat
                </Tabs.Trigger>
              </>
            )}
          </Tabs.List>

          <Tabs.Content value="general">
            <div className="grid gap-4">
              <GeneralSettings config={config} onSave={savePatch} musicTracks={musicTracks} />
              <RealtimeMusicLibrary onChange={setMusicTracks} />
              <ApiAccessSettings config={config} onSave={savePatch} />
              <PrivacySettings config={config} onSave={savePatch} />
              <SelfUpdateSettings />
              <ConfigOverrides
                onReset={() => void api.config.get().then(setConfig).catch(() => undefined)}
              />
            </div>
          </Tabs.Content>

          <Tabs.Content value="gpus">
            <div className="grid gap-4">
              <GPUSettings gpus={gpus} config={config} onSave={savePatch} />
              <MultiGpuLoadSettings gpus={gpus} config={config} onSave={savePatch} />
            </div>
          </Tabs.Content>

          <Tabs.Content value="backends">
            <div className="grid gap-4">
              <p className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground" data-testid="backends-moved">
                La configuración de cada backend (valores por defecto de vLLM, SGLang, llama.cpp, Diffusers, Whisper y TensorRT-LLM, y el
                servidor Ollama) está ahora en su tarjeta de{" "}
                <RouterLink to="/backends" className="text-primary underline">
                  Backends
                </RouterLink>
                .
              </p>
            </div>
          </Tabs.Content>

          <Tabs.Content value="storage">
            <div className="grid gap-4">
              <StorageSettings localModels={localModels} config={config} onSave={savePatch} />
              <GlobalSchedules config={config} onSave={savePatch} />
            </div>
          </Tabs.Content>

          <Tabs.Content value="generation">
            <div className="grid gap-4">
              <GenerationServicesSettings config={config} gpus={gpus} onSave={savePatch} />
            </div>
          </Tabs.Content>

          <Tabs.Content value="routing">
            <div className="grid gap-4">
              <RoutingSettings config={config} onSave={savePatch} />
            </div>
          </Tabs.Content>

          <Tabs.Content value="priorities">
            <PrioritiesSettings config={config} onSave={savePatch} />
          </Tabs.Content>

          {isManager && (
            <Suspense fallback={<SkeletonList count={3} className="h-24" />}>
              <Tabs.Content value="agents">{tab === "agents" && <Agents />}</Tabs.Content>
              <Tabs.Content value="mcp">{tab === "mcp" && <MCPServers />}</Tabs.Content>
              <Tabs.Content value="openai-compat">{tab === "openai-compat" && <OpenAICompat />}</Tabs.Content>
            </Suspense>
          )}
        </Tabs.Root>
      )}
    </div>
  )
}
