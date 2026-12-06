import { useCallback, useEffect, useMemo, useState } from "react"
import {
  AudioLines,
  Box,
  Clapperboard,
  Image as ImageIcon,
  Layers,
  MessageSquare,
  MessageSquarePlus,
  Radio,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react"
import { useSearchParams } from "react-router"
import * as Tooltip from "@radix-ui/react-tooltip"
import { toast } from "sonner"
import { api } from "@/api/client"
import { useAgentsStore } from "@/stores/agentsStore"
import { AudioInterface } from "@/components/playground/AudioInterface"
import { ChatInterface } from "@/components/playground/ChatInterface"
import { ImageInterface } from "@/components/playground/ImageInterface"
import { Model3DInterface } from "@/components/playground/Model3DInterface"
import { MusicInterface } from "@/components/playground/MusicInterface"
import { UpscaleImageInterface } from "@/components/playground/UpscaleImageInterface"
import { UpscaleVideoInterface } from "@/components/playground/UpscaleVideoInterface"
import { ModelSelector, ModelStatusChip } from "@/components/playground/ModelSelector"
import { ParamsPanel, type PlaygroundParams } from "@/components/playground/ParamsPanel"
import { PoolingInterface } from "@/components/playground/PoolingInterface"
import { RealtimeInterface } from "@/components/playground/RealtimeInterface"
import { NodeSelector } from "@/components/playground/NodeSelector"
import { VideoInterface, type VideoDraft } from "@/components/playground/VideoInterface"
import { cn } from "@/lib/cn"
import type { ModelState } from "@/types"

type TaskTab = "text" | "image" | "video" | "audio" | "embeddings" | "realtime" | "3d"

const isEncoder = (m: ModelState) => Boolean(m.capabilities.rerank || m.capabilities.score || (m.capabilities.embeddings && !m.capabilities.chat))

const TAB_DEFS: Array<{
  id: TaskTab
  label: string
  icon: typeof MessageSquare
  matches: (m: ModelState) => boolean
  emptyHint: string
}> = [
  {
    id: "text",
    label: "Texto",
    icon: MessageSquare,
    // Los rerankers de vLLM anuncian chat/completion, pero no conversan.
    matches: (m) => (m.capabilities.chat || m.capabilities.completion) && !isEncoder(m),
    emptyHint: "No hay modelos de chat. Descarga uno en Get models o elige un agente.",
  },
  {
    id: "image",
    label: "Imagen",
    icon: ImageIcon,
    // Generar, editar o escalar (upscalers): el modelo elegido decide la herramienta.
    matches: (m) => m.capabilities.imageGeneration || m.capabilities.imageEditing || Boolean(m.capabilities.imageUpscaling),
    emptyHint: "No hay modelos de imagen. Instala qwen-image-2.1, qwen-image-edit-plus o un upscaler desde Get models.",
  },
  {
    id: "video",
    label: "Vídeo",
    icon: Clapperboard,
    // Por backend también: un modelo que nunca se ha cargado aún no publica capacidades.
    matches: (m) => Boolean(m.capabilities.videoGeneration) || m.backendType === "comfyui_video" || Boolean(m.capabilities.videoUpscaling),
    emptyHint: "No hay modelos de vídeo. Instala el backend comfyui_video y LTX-2.5, o un upscaler.",
  },
  {
    id: "audio",
    label: "Audio",
    icon: AudioLines,
    matches: (m) => m.capabilities.audioTranscription || m.capabilities.tts || m.capabilities.musicGeneration,
    emptyHint: "No hay modelos de audio (transcripción, voz o música).",
  },
  {
    id: "embeddings",
    label: "Embeddings",
    icon: Layers,
    matches: (m) => m.capabilities.embeddings || m.capabilities.pooling || m.capabilities.rerank || Boolean(m.capabilities.score),
    emptyHint: "No hay modelos de embeddings ni rerank.",
  },
  {
    id: "3d",
    label: "3D",
    icon: Box,
    // Sin modelo: usa el servicio TRELLIS.2 (solo sale si existe).
    matches: () => false,
    emptyHint: "",
  },
  {
    id: "realtime",
    label: "Realtime",
    icon: Radio,
    matches: () => true,
    emptyHint: "",
  },
]

function suggestTab(model: ModelState | null): TaskTab {
  if (!model) return "text"
  if (model.capabilities.imageGeneration || model.capabilities.imageEditing || model.capabilities.imageUpscaling) return "image"
  if (model.capabilities.videoGeneration || model.backendType === "comfyui_video" || model.capabilities.videoUpscaling) return "video"
  if (model.capabilities.audioTranscription || model.capabilities.tts || model.capabilities.musicGeneration) return "audio"
  if (isEncoder(model) || model.capabilities.pooling) return "embeddings"
  return "text"
}

const DEFAULT_PARAMS: PlaygroundParams = {
  temperature: 0.7,
  maxTokens: 1024,
  topP: 0.9,
  systemPrompt: "You are a helpful assistant.",
}

/** El Playground. Se queda montado aunque se navegue a otra sección
 *  (``active`` = es la ruta visible): así no se pierde lo que haya en marcha. */
export function Playground({ active = true }: { active?: boolean }) {
  const [loading, setLoading] = useState(true)
  const [models, setModels] = useState<ModelState[]>([])
  const [searchParams, setSearchParams] = useSearchParams()
  const [tab, setTab] = useState<TaskTab>("text")
  // Cada pestaña recuerda su modelo: ir a Imagen y volver no cambia el del chat.
  const [selectedByTab, setSelectedByTab] = useState<Partial<Record<TaskTab, string>>>({})
  // Las pestañas visitadas siguen montadas (ocultas) para no perder su trabajo.
  const [visited, setVisited] = useState<Set<TaskTab>>(() => new Set(["text"]))
  const [params, setParams] = useState<PlaygroundParams>(DEFAULT_PARAMS)
  const [showParams, setShowParams] = useState(() => typeof window !== "undefined" && window.innerWidth >= 1280)
  const [chatKey, setChatKey] = useState(0)
  const [imageDraft, setImageDraft] = useState<{ url: string; prompt: string } | null>(null)
  const [videoDraft, setVideoDraft] = useState<VideoDraft | null>(null)

  const [has3d, setHas3d] = useState(false)
  useEffect(() => {
    api.services
      .list()
      .then((list) => setHas3d(list.some((sv) => sv.serviceId === "trellis2" && sv.enabled)))
      .catch(() => setHas3d(false))
  }, [])
  const agents = useAgentsStore((s) => s.agents)
  const fetchAgents = useAgentsStore((s) => s.fetchAll)

  const openTab = useCallback((next: TaskTab) => {
    setTab(next)
    setVisited((v) => (v.has(next) ? v : new Set(v).add(next)))
  }, [])

  const load = useCallback(async () => {
    try {
      setModels(await api.models.list())
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudieron cargar los modelos")
    } finally {
      setLoading(false)
    }
  }, [])

  // Solo se refresca mientras se ve; al volver, se refresca al momento.
  useEffect(() => {
    if (!active) return
    void load()
    void fetchAgents()
    const timer = window.setInterval(() => void load(), 30_000)
    return () => window.clearInterval(timer)
  }, [active, load, fetchAgents])

  // ?model=… (p. ej. «Usar en el Playground» desde Agentes o Modelos): elige
  // ese modelo y su pestaña, también con el Playground ya abierto.
  const linked = searchParams.get("model")
  useEffect(() => {
    if (!linked || (!models.length && !linked.startsWith("agent/"))) return
    const model = models.find((m) => m.modelId === linked) ?? null
    const target = linked.startsWith("agent/") ? "text" : suggestTab(model)
    setSelectedByTab((s) => ({ ...s, [target]: linked }))
    openTab(target)
    const next = new URLSearchParams(searchParams)
    next.delete("model")
    setSearchParams(next, { replace: true })
  }, [linked, models, openTab, searchParams, setSearchParams])

  // Los agentes también salen en /ocabra/models (backend ocabra-agent): en
  // el selector van en su grupo, desde la lista de agentes.
  const realModels = useMemo(() => models.filter((m) => (m.backendType as string) !== "ocabra-agent"), [models])
  const modelsFor = useCallback(
    (t: TaskTab) => (t === "realtime" ? realModels : realModels.filter(TAB_DEFS.find((d) => d.id === t)!.matches)),
    [realModels],
  )

  // Modelo de cada pestaña: el elegido si sigue existiendo; si no, el primero
  // cargado y, si no hay, el primero disponible (nunca un agente por defecto).
  const modelFor = useCallback(
    (t: TaskTab): string => {
      const chosen = selectedByTab[t]
      const list = modelsFor(t)
      if (chosen && (chosen.startsWith("agent/") ? t === "text" : list.some((m) => m.modelId === chosen))) return chosen
      return (list.find((m) => m.status === "loaded") ?? list[0])?.modelId ?? ""
    },
    [selectedByTab, modelsFor],
  )

  const selectedModelId = modelFor(tab)
  const filteredModels = modelsFor(tab)
  const selectedAgent = useMemo(
    () => (selectedModelId.startsWith("agent/") ? agents.find((a) => `agent/${a.slug}` === selectedModelId) ?? null : null),
    [agents, selectedModelId],
  )
  const selectedModel = models.find((m) => m.modelId === selectedModelId) ?? null
  const agentBaseModel = selectedAgent?.baseModelId ? models.find((m) => m.modelId === selectedAgent.baseModelId) ?? null : null
  const effectiveModel = selectedAgent ? agentBaseModel : selectedModel
  const hasVideoModel = modelsFor("video").length > 0
  const textModelId = modelFor("text")
  const textAgent = textModelId.startsWith("agent/") ? agents.find((a) => `agent/${a.slug}` === textModelId) ?? null : null
  const textModel = textAgent?.baseModelId
    ? models.find((m) => m.modelId === textAgent.baseModelId) ?? null
    : models.find((m) => m.modelId === textModelId) ?? null
  const paramsVisible = showParams && tab === "text"
  const select = (id: string) => setSelectedByTab((s) => ({ ...s, [tab]: id }))
  const modelOf = (t: TaskTab) => models.find((m) => m.modelId === modelFor(t)) ?? null

  if (loading) {
    return (
      <div className="space-y-2" role="status" aria-label="Cargando modelos">
        <div className="h-10 animate-pulse rounded-md bg-muted" />
        <div className="h-80 animate-pulse rounded-md bg-muted" />
      </div>
    )
  }

  // ``hidden`` va con !important: si no, el ``grid`` del chat lo pisaba.
  const pane = (t: TaskTab) => cn("h-full min-h-0", tab !== t && "!hidden")

  return (
    // Alto de la ventana menos la cabecera de la app: el campo de escribir y
    // los resultados quedan siempre a la vista, sin scroll de página.
    <div className="flex h-[calc(100dvh-7.5rem)] min-h-[520px] flex-col gap-3" data-testid="playground">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex flex-wrap items-center gap-0.5 rounded-md border border-border bg-card p-0.5" role="tablist">
          {TAB_DEFS.filter((def) => def.id !== "3d" || has3d).map((def) => {
            const Icon = def.icon
            const count = def.id === "realtime" || def.id === "3d" ? null : modelsFor(def.id).length
            const on = tab === def.id
            return (
              <button
                key={def.id}
                type="button"
                role="tab"
                aria-selected={on}
                onClick={() => openTab(def.id)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-sm px-2.5 py-1 text-sm transition-colors",
                  on ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground",
                )}
              >
                <Icon size={14} />
                {def.label}
                {count !== null && count > 0 && (
                  <span className={cn("rounded-full px-1.5 text-[10px]", on ? "bg-primary-foreground/20" : "bg-muted")}>{count}</span>
                )}
              </button>
            )
          })}
        </div>
        <div className="ml-auto">
          <NodeSelector />
        </div>
      </div>

      {tab !== "realtime" && tab !== "3d" && (
        <div className="relative z-30 flex flex-wrap items-center gap-2">
          <ModelSelector models={filteredModels} selectedModelId={selectedModelId} onSelect={select} agents={tab === "text" ? agents : []} />
          <ModelStatusChip model={effectiveModel} agentModel={Boolean(selectedAgent)} />
          {selectedAgent && <AgentChip slug={selectedAgent.slug} systemPrompt={selectedAgent.systemPrompt} />}
          {tab === "text" && (
            <>
              <button
                type="button"
                onClick={() => setChatKey((k) => k + 1)}
                className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-sm text-muted-foreground hover:bg-muted hover:text-foreground"
                title="Empieza una conversación nueva (la actual se descarta)"
              >
                <MessageSquarePlus size={14} />
                <span className="hidden sm:inline">Nueva</span>
              </button>
              <button
                type="button"
                onClick={() => setShowParams((p) => !p)}
                aria-pressed={showParams}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-sm",
                  showParams ? "border-primary/40 bg-primary/10 text-primary" : "border-border text-muted-foreground hover:bg-muted hover:text-foreground",
                )}
                title={showParams ? "Ocultar parámetros" : "Mostrar parámetros"}
              >
                <SlidersHorizontal size={14} />
                <span className="hidden sm:inline">Parámetros</span>
              </button>
            </>
          )}
        </div>
      )}

      {tab !== "realtime" && tab !== "3d" && filteredModels.length === 0 && !selectedAgent && (
        <div role="status" className="rounded-md border border-border bg-card px-3 py-3 text-sm text-muted-foreground">
          {TAB_DEFS.find((t) => t.id === tab)?.emptyHint}
        </div>
      )}

      <div className="min-h-0 flex-1">
        {visited.has("text") && (
          <div className={cn(pane("text"), "grid grid-rows-[minmax(0,1fr)] gap-3", paramsVisible && "xl:grid-cols-[minmax(0,1fr)_300px]")}>
            <section className="h-full min-h-0">
              <ChatInterface
                key={chatKey}
                modelId={textModelId}
                backendType={models.find((m) => m.modelId === textModelId)?.backendType ?? null}
                params={textAgent ? { ...params, systemPrompt: "" } : params}
                modelContextLength={textModel?.capabilities.contextLength ?? null}
                audioInputCapable={Boolean(textModel?.capabilities.audioInput)}
              />
            </section>
            {paramsVisible && (
              <div className="min-h-0 overflow-y-auto">
                <ParamsPanel
                  params={params}
                  onChange={setParams}
                  disableSystemPrompt={Boolean(textAgent)}
                  modelContextLength={textModel?.capabilities.contextLength ?? null}
                />
              </div>
            )}
          </div>
        )}
        {visited.has("image") && (
          <div className={cn(pane("image"), "overflow-y-auto")}>
            {modelOf("image")?.capabilities.imageUpscaling && !modelOf("image")?.capabilities.imageGeneration && !modelOf("image")?.capabilities.imageEditing ? (
              <UpscaleImageInterface modelId={modelFor("image")} active={active && tab === "image"} />
            ) : (
            <ImageInterface
              modelId={modelFor("image")}
              canGenerate={Boolean(modelOf("image")?.capabilities.imageGeneration)}
              canEdit={Boolean(modelOf("image")?.capabilities.imageEditing)}
              supportsMultiRef={modelFor("image") === "qwen-image-edit-plus" || modelFor("image").endsWith("/qwen-image-edit-plus")}
              editDraft={imageDraft}
              onDraftConsumed={() => setImageDraft(null)}
              onSendToEdit={(url, prompt) => setImageDraft({ url, prompt })}
              onSendToVideo={
                hasVideoModel
                  ? (url, prompt) => {
                      setVideoDraft({ url, prompt })
                      openTab("video")
                    }
                  : undefined
              }
            />
            )}
          </div>
        )}
        {visited.has("video") && (
          <div className={cn(pane("video"), "overflow-y-auto")}>
            {modelOf("video")?.capabilities.videoUpscaling && !modelOf("video")?.capabilities.videoGeneration && modelOf("video")?.backendType !== "comfyui_video" ? (
              <UpscaleVideoInterface modelId={modelFor("video")} active={active && tab === "video"} />
            ) : (
              <VideoInterface modelId={modelFor("video")} draft={videoDraft} onDraftConsumed={() => setVideoDraft(null)} />
            )}
          </div>
        )}
        {visited.has("audio") && (
          <div className={cn(pane("audio"), "overflow-y-auto")}>
            {modelOf("audio")?.capabilities.musicGeneration ? (
              <MusicInterface modelId={modelFor("audio")} active={active && tab === "audio"} />
            ) : (
            <AudioInterface
              modelId={modelFor("audio")}
              backendType={modelOf("audio")?.backendType ?? null}
              canTranscribe={Boolean(modelOf("audio")?.capabilities.audioTranscription)}
              canTTS={Boolean(modelOf("audio")?.capabilities.tts)}
            />
            )}
          </div>
        )}
        {visited.has("embeddings") && (
          <div className={cn(pane("embeddings"), "overflow-y-auto")}>
            <PoolingInterface
              modelId={modelFor("embeddings")}
              embeddingsCapable={Boolean(modelOf("embeddings")?.capabilities.embeddings)}
              poolingCapable={Boolean(modelOf("embeddings")?.capabilities.pooling)}
              scoreCapable={Boolean(modelOf("embeddings")?.capabilities.score)}
              rerankCapable={Boolean(modelOf("embeddings")?.capabilities.rerank)}
              classificationCapable={Boolean(modelOf("embeddings")?.capabilities.classification)}
            />
          </div>
        )}
        {visited.has("3d") && (
          <div className={cn(pane("3d"), "overflow-y-auto")}>
            <Model3DInterface active={active && tab === "3d"} />
          </div>
        )}
        {visited.has("realtime") && (
          <div className={cn(pane("realtime"), "overflow-y-auto")}>
            <RealtimeInterface models={realModels} agents={agents} />
          </div>
        )}
      </div>
    </div>
  )
}

/** «Agente»: el system prompt y las herramientas los pone él. */
function AgentChip({ slug, systemPrompt }: { slug: string; systemPrompt: string }) {
  return (
    <Tooltip.Provider delayDuration={200}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span className="inline-flex cursor-help items-center gap-1 rounded-full bg-primary/15 px-2.5 py-1 text-xs text-primary" role="status">
            <Sparkles size={12} /> agente: system prompt y tools propios
          </span>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content side="bottom" className="z-50 max-w-md whitespace-pre-wrap rounded-md border border-border bg-popover p-3 text-xs shadow-md">
            <p className="mb-1 font-semibold">agent/{slug}</p>
            <p className="font-mono text-[11px] text-muted-foreground">
              {systemPrompt.slice(0, 600)}
              {systemPrompt.length > 600 ? "…" : ""}
            </p>
            <Tooltip.Arrow className="fill-border" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  )
}
