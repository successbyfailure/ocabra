import { Download, Heart, Lock } from "lucide-react"
import { BackendIcons, compatibleToItems } from "@/components/models/BackendIcons"
import { KIND_LABELS, type SearchResult } from "@/lib/modelSearch"
import type { VariantFit } from "@/components/explore/DevicePlacementPicker"

function compact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`
  return String(n)
}

function relative(iso: string | null | undefined): string | null {
  if (!iso) return null
  const t = Date.parse(iso)
  if (Number.isNaN(t)) return null
  const days = Math.floor((Date.now() - t) / 86_400_000)
  if (days < 1) return "hoy"
  if (days < 30) return `hace ${days} d`
  if (days < 365) return `hace ${Math.floor(days / 30)} m`
  return `hace ${Math.floor(days / 365)} a`
}

const FIT_STYLE: Record<VariantFit, { label: string; cls: string; title: string }> = {
  gpu: {
    label: "Cabe en GPU",
    cls: "bg-emerald-500/15 text-emerald-300",
    title: "La variante sugerida cabe entera en una GPU de este servidor.",
  },
  split: {
    label: "Repartido entre GPUs",
    cls: "bg-sky-500/15 text-sky-300",
    title: "Cabe usando varias GPUs a la vez.",
  },
  ram: {
    label: "Necesita RAM",
    cls: "bg-amber-500/15 text-amber-300",
    title: "Solo cabe dejando parte en la RAM del sistema: funciona, pero más lento.",
  },
  too_big: {
    label: "No cabe",
    cls: "bg-red-500/15 text-red-300",
    title: "Ni sumando VRAM y RAM libres: busca una variante más pequeña.",
  },
  unknown: { label: "", cls: "", title: "" },
}

interface Props {
  result: SearchResult
  onInstall: (result: SearchResult) => void
}

export function ModelResultCard({ result, onInstall }: Props) {
  const { hf, ollama } = result
  const title = hf ? hf.modelName : ollama?.name ?? ""
  const subtitle = hf ? hf.repoId : ollama?.description ?? ""
  const unsupported = hf?.compatibility === "unsupported"
  const fit = FIT_STYLE[result.fit]
  const kindLabel = result.kind === "other" ? null : KIND_LABELS[result.kind]
  const sizeGb = hf?.sizeGb ?? null
  const ggufOnly = result.formats.length === 1 && result.formats[0] === "gguf"

  return (
    <article
      className="flex flex-col gap-2 rounded-lg border border-border bg-card p-4 transition-colors hover:border-primary/40"
      data-testid="model-result"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h3 className="truncate font-medium" title={title}>
              {title}
            </h3>
            {hf?.gated && (
              <span title="Gated: necesita aceptar la licencia en Hugging Face y HF_TOKEN">
                <Lock size={13} className="text-amber-400" />
              </span>
            )}
          </div>
          <p className="line-clamp-2 text-xs text-muted-foreground" title={subtitle}>
            {subtitle}
          </p>
        </div>
        <button
          type="button"
          onClick={() => onInstall(result)}
          disabled={unsupported}
          title={unsupported ? hf?.compatibilityReason ?? "No instalable con los backends actuales" : undefined}
          className="shrink-0 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground disabled:opacity-50"
        >
          Instalar
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <span
          className={`rounded px-1.5 py-0.5 font-medium ${
            result.source === "ollama" ? "bg-violet-500/15 text-violet-300" : "bg-yellow-500/15 text-yellow-300"
          }`}
        >
          {result.source === "ollama" ? "Ollama" : "Hugging Face"}
        </span>
        {kindLabel && <span className="rounded bg-muted px-1.5 py-0.5 text-foreground">{kindLabel}</span>}
        {hf?.parametersB != null && (
          <span className="rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
            {hf.parametersB < 1 ? `${Math.round(hf.parametersB * 1000)}M` : `${hf.parametersB.toFixed(1)}B`} parám.
          </span>
        )}
        {sizeGb != null && (
          <span
            className="rounded bg-muted px-1.5 py-0.5 text-muted-foreground"
            title={ggufOnly ? "Tamaño estimado del fichero Q4_K_M" : "Tamaño de los pesos"}
          >
            ≈{sizeGb.toFixed(1)} GB{ggufOnly ? " (Q4)" : ""}
          </span>
        )}
        {result.formats.map((f) => (
          <span key={f} className="rounded border border-border px-1.5 py-0.5 uppercase text-muted-foreground">
            {f}
          </span>
        ))}
        {hf?.contextLength != null && (
          <span className="rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
            ctx {Math.round(hf.contextLength / 1024)}k
          </span>
        )}
        {(ollama?.capabilities ?? [])
          .filter((c) => c !== "embedding" && c !== "vision")
          .map((c) => (
            <span key={c} className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-indigo-300">
              {c}
            </span>
          ))}
      </div>

      {ollama && (ollama.sizes ?? []).length > 0 && (
        <div className="flex flex-wrap gap-1 text-xs">
          {(ollama.sizes ?? []).map((s) => (
            <span
              key={s}
              className={`rounded px-1.5 py-0.5 ${
                s === result.largestOnGpu ? "bg-emerald-500/15 text-emerald-300" : "bg-muted text-muted-foreground"
              }`}
            >
              {s}
            </span>
          ))}
        </div>
      )}

      <div className="mt-auto flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          {fit.label && (
            <span className={`rounded px-1.5 py-0.5 font-medium ${fit.cls}`} title={fit.title}>
              {fit.label}
              {result.largestOnGpu && result.fit === "gpu" ? ` (hasta ${result.largestOnGpu})` : ""}
            </span>
          )}
          {hf && (
            <span className="inline-flex items-center gap-1" title="Descargas en Hugging Face">
              <Download size={11} />
              {compact(hf.downloads)}
            </span>
          )}
          {hf && hf.likes > 0 && (
            <span className="inline-flex items-center gap-1">
              <Heart size={11} />
              {compact(hf.likes)}
            </span>
          )}
          {ollama && ollama.pulls > 0 && (
            <span className="inline-flex items-center gap-1" title="Descargas en Ollama">
              <Download size={11} />
              {compact(ollama.pulls)}
            </span>
          )}
          {hf && relative(hf.lastModified) && <span>{relative(hf.lastModified)}</span>}
        </div>
        {result.compatibleBackends.length > 0 && (
          <BackendIcons items={compatibleToItems(result.compatibleBackends)} />
        )}
      </div>
      {hf?.compatibility === "warning" && hf.compatibilityReason && (
        <p className="text-xs text-amber-300/90">{hf.compatibilityReason}</p>
      )}
      {unsupported && hf?.compatibilityReason && (
        <p className="text-xs text-red-300/90">{hf.compatibilityReason}</p>
      )}
    </article>
  )
}
