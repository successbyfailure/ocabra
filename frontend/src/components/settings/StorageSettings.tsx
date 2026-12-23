import { useEffect, useMemo, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { toast } from "sonner"
import { api } from "@/api/client"
import { ModelAccessNotice } from "@/components/models/ModelAccessNotice"
import type { BackendType, LocalModel, ServerConfig } from "@/types"

// Backends that can serve a bare GGUF file. Both llama.cpp backends read the
// same config section, so the same file works with either; bitnet only makes
// sense for ternary quants but the user is the one who knows.
const GGUF_BACKENDS: BackendType[] = ["llamacpp_mks", "llama_cpp", "bitnet"]

interface StorageSettingsProps {
  localModels: LocalModel[]
  config: ServerConfig
  onSave: (patch: Partial<ServerConfig>) => Promise<void>
}

export function StorageSettings({ localModels, config, onSave }: StorageSettingsProps) {
  const [downloadDir, setDownloadDir] = useState(config.downloadDir)
  const [confirmOpen, setConfirmOpen] = useState(false)
  // Per-file backend choice for the "register" action, keyed by path.
  const [backendChoice, setBackendChoice] = useState<Record<string, BackendType>>({})
  const [registering, setRegistering] = useState<string | null>(null)
  // Names of what each «registrar» just created, keyed by path: the notice of
  // who can use it shows under that file.
  const [registered, setRegistered] = useState<Record<string, { key: string; aliases: string[] }>>({})

  const registerLocal = async (model: LocalModel) => {
    const backendType = backendChoice[model.path] ?? GGUF_BACKENDS[0]
    setRegistering(model.path)
    try {
      const state = (await api.registry.registerLocal({
        modelRef: model.modelId,
        path: model.path,
        backendType,
      })) as { model_id?: unknown; model_key?: unknown } | null
      const modelId = typeof state?.model_id === "string" ? state.model_id : ""
      const key = typeof state?.model_key === "string" && state.model_key ? state.model_key : modelId
      if (key) {
        setRegistered((prev) => ({
          ...prev,
          [model.path]: { key, aliases: modelId && modelId !== key ? [modelId] : [] },
        }))
      }
      toast.success(`${model.modelId} registrado en ${backendType}`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "No se pudo registrar")
    } finally {
      setRegistering(null)
    }
  }

  useEffect(() => {
    setDownloadDir(config.downloadDir)
  }, [config.downloadDir])

  const maxSize = useMemo(
    () => Math.max(1, ...localModels.map((model) => model.sizeGb)),
    [localModels],
  )

  const save = async () => {
    try {
      await onSave({ downloadDir })
      toast.success("Storage settings guardadas")
    } catch {
      // page-level toast is shown in Settings
    }
  }

  const clearCache = () => {
    localStorage.removeItem("ocabra.hfCache")
    toast.success("Cache local de UI limpiada")
    setConfirmOpen(false)
  }

  return (
    <section className="space-y-3 rounded-lg border border-border bg-card p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">Storage</h2>

      <div className="space-y-2">
        {localModels.map((model) => {
          const ratio = Math.max(8, (model.sizeGb / maxSize) * 100)
          const isOllamaShared = model.source === "ollama-shared"
          return (
            <div key={`${model.modelId}::${model.path}`} className="space-y-1">
              <div className="flex justify-between gap-2 text-xs text-muted-foreground">
                <span className="flex items-center gap-2 truncate">
                  <span className="truncate" title={model.path}>
                    {model.modelId}
                  </span>
                  {isOllamaShared && (
                    <span
                      className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-sky-200"
                      title="Compartido desde Ollama: el blob GGUF que Ollama ya tiene bajado se puede servir con nuestro llama.cpp sin volver a descargarlo. Usa «registrar» para darlo de alta."
                    >
                      via Ollama
                    </span>
                  )}
                  <span className="rounded bg-muted px-1.5 py-0.5 text-[10px] uppercase tracking-wide">
                    {model.backendType}
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-2">
                  {(model.source === "gguf" || isOllamaShared) && (
                    <>
                      <select
                        value={backendChoice[model.path] ?? GGUF_BACKENDS[0]}
                        onChange={(event) =>
                          setBackendChoice((prev) => ({
                            ...prev,
                            [model.path]: event.target.value as BackendType,
                          }))
                        }
                        className="rounded border border-border bg-background px-1 py-0.5 text-[10px]"
                        title="Backend con el que se servirá este fichero"
                      >
                        {GGUF_BACKENDS.map((backend) => (
                          <option key={backend} value={backend}>
                            {backend}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        onClick={() => void registerLocal(model)}
                        disabled={registering === model.path}
                        className="rounded border border-border px-1.5 py-0.5 text-[10px] hover:bg-muted disabled:opacity-50"
                        title="Dar de alta este fichero como modelo, sin volver a descargarlo"
                      >
                        {registering === model.path ? "..." : "registrar"}
                      </button>
                    </>
                  )}
                  {model.sizeGb.toFixed(2)} GB
                </span>
              </div>
              <div className="h-2 rounded-full bg-muted">
                <div
                  className={`h-full rounded-full ${
                    isOllamaShared ? "bg-sky-400" : "bg-sky-500"
                  }`}
                  style={{ width: `${ratio}%` }}
                />
              </div>
              {registered[model.path] && (
                <div className="pt-1">
                  <ModelAccessNotice
                    modelKey={registered[model.path].key}
                    aliases={registered[model.path].aliases}
                  />
                </div>
              )}
            </div>
          )
        })}
      </div>

      <label className="block text-sm text-muted-foreground">
        MODELS_DIR
        <input
          value={config.modelsDir}
          readOnly
          className="mt-1 w-full rounded-md border border-border bg-muted/30 px-3 py-2 text-muted-foreground"
        />
        <p className="mt-1 text-xs text-muted-foreground">
          Gestionado por el entorno del contenedor. No se cambia en runtime desde la UI.
        </p>
      </label>

      <label className="block text-sm text-muted-foreground">
        Carpeta de descarga de modelos
        <input
          value={downloadDir}
          onChange={(event) => setDownloadDir(event.target.value)}
          className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
        />
      </label>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => void save()}
          className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground"
        >
          Guardar Storage
        </button>
        <button
          type="button"
          onClick={() => setConfirmOpen(true)}
          className="rounded-md border border-red-500/40 px-3 py-2 text-sm text-red-200 hover:bg-red-500/20"
        >
          Limpiar cache HuggingFace
        </button>
      </div>

      <Dialog.Root open={confirmOpen} onOpenChange={setConfirmOpen}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[95vw] max-w-md -translate-x-1/2 -translate-y-1/2 rounded-lg border border-border bg-card p-5">
            <Dialog.Title className="text-lg font-semibold">Limpiar cache HF</Dialog.Title>
            <Dialog.Description className="mt-1 text-sm text-muted-foreground">
              Esta accion limpia el estado local de cache en UI. La limpieza del cache real en backend aun no esta cableada.
            </Dialog.Description>
            <div className="mt-4 flex justify-end gap-2">
              <Dialog.Close className="rounded-md border border-border px-3 py-2 text-sm hover:bg-muted">
                Cancelar
              </Dialog.Close>
              <button
                type="button"
                onClick={clearCache}
                className="rounded-md border border-red-500/40 px-3 py-2 text-sm text-red-200 hover:bg-red-500/20"
              >
                Limpiar
              </button>
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </section>
  )
}
