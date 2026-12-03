import { useEffect, useRef, useState } from "react"
import { toast } from "sonner"
import { cn } from "@/lib/cn"
import { playgroundFetch } from "@/lib/playgroundNode"

interface PoolingInterfaceProps {
  modelId: string
  embeddingsCapable?: boolean
  poolingCapable?: boolean
  scoreCapable: boolean
  rerankCapable: boolean
  classificationCapable: boolean
}

type Mode = "embeddings" | "rerank" | "score" | "classify" | "pooling"

const MODE_LABEL: Record<Mode, string> = {
  embeddings: "Similitud",
  rerank: "Rerank",
  score: "Score",
  classify: "Clasificar",
  pooling: "Pooling (crudo)",
}

const SAMPLE_TEXTS = "El gato duerme en el sofá.\nUn felino descansa sobre el sillón.\nLa bolsa ha subido un 2 % hoy.\nThe cat is sleeping on the couch."
const SAMPLE_QUERY = "¿Cómo reparto un modelo entre dos GPUs?"
const SAMPLE_DOCS = "llama.cpp reparte las capas entre GPUs con --tensor-split.\nLa receta de la paella lleva azafrán.\nCon split-mode row cada capa se divide por filas entre tarjetas.\nEl Real Madrid ganó ayer."

const lines = (text: string) => text.split("\n").map((l) => l.trim()).filter(Boolean)

async function post(path: string, body: unknown, signal: AbortSignal): Promise<Record<string, unknown>> {
  const response = await playgroundFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify(body),
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = payload?.error?.message ?? payload?.detail?.error?.message ?? payload?.detail ?? `HTTP ${response.status}`
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail))
  }
  return payload
}

const cosine = (a: number[], b: number[]) => {
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0
}

/** Barra horizontal 0–1 (o relativa al máximo) con el número al lado. */
function ScoreBar({ value, max = 1 }: { value: number; max?: number }) {
  const pct = Math.max(0, Math.min(1, max > 0 ? value / max : 0)) * 100
  return (
    <div className="flex items-center gap-2">
      <div className="h-2 w-32 overflow-hidden rounded bg-muted">
        <div className="h-full bg-primary" style={{ width: `${pct}%` }} />
      </div>
      <span className="w-14 text-right font-mono text-xs tabular-nums">{value.toFixed(3)}</span>
    </div>
  )
}

/**
 * Embeddings, rerank, score y clasificación. Solo ofrece los modos que el
 * modelo sabe hacer, y enseña el resultado como algo legible (similitud entre
 * textos, documentos ordenados por relevancia) con el JSON a un clic.
 */
export function PoolingInterface({
  modelId,
  embeddingsCapable = true,
  poolingCapable = false,
  scoreCapable,
  rerankCapable,
  classificationCapable,
}: PoolingInterfaceProps) {
  const modes: Mode[] = [
    ...(embeddingsCapable ? (["embeddings"] as Mode[]) : []),
    ...(rerankCapable ? (["rerank"] as Mode[]) : []),
    ...(scoreCapable ? (["score"] as Mode[]) : []),
    ...(classificationCapable ? (["classify"] as Mode[]) : []),
    ...(poolingCapable ? (["pooling"] as Mode[]) : []),
  ]
  const [mode, setMode] = useState<Mode>(modes[0] ?? "embeddings")
  useEffect(() => {
    if (modes.length && !modes.includes(mode)) setMode(modes[0])
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modes.join(","), mode])

  const [texts, setTexts] = useState(SAMPLE_TEXTS)
  const [dimensions, setDimensions] = useState("")
  const [query, setQuery] = useState(SAMPLE_QUERY)
  const [docs, setDocs] = useState(SAMPLE_DOCS)
  const [single, setSingle] = useState("Este servidor de modelos funciona de maravilla.")
  const [running, setRunning] = useState(false)
  const [raw, setRaw] = useState<unknown>(null)
  const [matrix, setMatrix] = useState<{ labels: string[]; values: number[][]; dims: number } | null>(null)
  const [ranked, setRanked] = useState<{ text: string; score: number }[] | null>(null)
  const [classes, setClasses] = useState<{ label: string; prob: number }[] | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const run = async () => {
    if (!modelId) return toast.error("Selecciona un modelo")
    const controller = new AbortController()
    abortRef.current = controller
    setRunning(true)
    setRaw(null)
    setMatrix(null)
    setRanked(null)
    setClasses(null)
    try {
      if (mode === "embeddings") {
        const input = lines(texts)
        if (input.length === 0) return
        const dims = Number(dimensions)
        const payload = await post(
          "/v1/embeddings",
          { model: modelId, input, ...(dims > 0 ? { dimensions: dims } : {}) },
          controller.signal,
        )
        const vectors = ((payload.data as { embedding: number[]; index: number }[]) ?? [])
          .sort((a, b) => a.index - b.index)
          .map((d) => d.embedding)
        setMatrix({ labels: input, values: vectors.map((a) => vectors.map((b) => cosine(a, b))), dims: vectors[0]?.length ?? 0 })
        // Los vectores son enormes: el JSON enseña solo el principio de cada uno.
        setRaw({ ...payload, data: vectors.map((v, i) => ({ index: i, embedding: [...v.slice(0, 8), `… (${v.length})`] })) })
      } else if (mode === "rerank" || mode === "score") {
        const documents = lines(docs)
        if (!query.trim() || documents.length === 0) return
        const payload =
          mode === "rerank"
            ? await post("/v1/rerank", { model: modelId, query: query.trim(), documents }, controller.signal)
            : await post("/v1/score", { model: modelId, queries: query.trim(), documents }, controller.signal)
        setRaw(payload)
        const items = ((payload.results ?? payload.data) as { index: number; relevance_score?: number; score?: number }[]) ?? []
        setRanked(
          items
            .map((r) => ({ text: documents[r.index] ?? `#${r.index}`, score: Number(r.relevance_score ?? r.score ?? 0) }))
            .sort((a, b) => b.score - a.score),
        )
      } else if (mode === "classify") {
        if (!single.trim()) return
        const payload = await post("/v1/classify", { model: modelId, input: single.trim() }, controller.signal)
        setRaw(payload)
        const first = ((payload.data as { label?: string; probs?: number[]; labels?: string[] }[]) ?? [])[0]
        if (first?.probs?.length) {
          const names = first.labels ?? first.probs.map((_, i) => (i === first.probs!.indexOf(Math.max(...first.probs!)) && first.label ? first.label : `clase ${i}`))
          setClasses(first.probs.map((p, i) => ({ label: names[i] ?? `clase ${i}`, prob: p })).sort((a, b) => b.prob - a.prob))
        }
      } else {
        if (!single.trim()) return
        setRaw(await post("/v1/pooling", { model: modelId, input: single.trim() }, controller.signal))
      }
    } catch (err) {
      if (controller.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) toast.info("Petición detenida")
      else toast.error(err instanceof Error ? err.message : "Error")
    } finally {
      abortRef.current = null
      setRunning(false)
    }
  }

  if (modes.length === 0) {
    return <p className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">Este modelo no declara embeddings, rerank, score ni clasificación.</p>
  }

  const field = "w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="pooling">
      <div className="flex flex-wrap items-center gap-1 rounded-md border border-border bg-muted/30 p-0.5" role="tablist" aria-label="Modo">
        {modes.map((m) => (
          <button
            key={m}
            type="button"
            role="tab"
            aria-selected={mode === m}
            onClick={() => {
              setMode(m)
              setRaw(null)
            }}
            className={cn("rounded px-3 py-1 text-sm", mode === m ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground")}
          >
            {MODE_LABEL[m]}
          </button>
        ))}
      </div>

      {mode === "embeddings" && (
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">Un texto por línea: se calcula el embedding de cada uno y cuánto se parecen entre sí (coseno).</p>
          <textarea value={texts} onChange={(e) => setTexts(e.target.value)} rows={5} className={field} aria-label="Textos" />
          <label className="inline-flex items-center gap-2 text-sm text-muted-foreground">
            Dimensiones
            <input
              value={dimensions}
              onChange={(e) => setDimensions(e.target.value.replace(/\D/g, ""))}
              placeholder="todas"
              className="w-24 rounded-md border border-border bg-background px-2 py-1 text-sm"
              title="Trunca y renormaliza el vector (Matryoshka); vacío = el tamaño del modelo"
            />
          </label>
        </div>
      )}
      {(mode === "rerank" || mode === "score") && (
        <div className="space-y-2">
          <p className="text-xs text-muted-foreground">
            {mode === "rerank" ? "Ordena los documentos (uno por línea) por relevancia para la consulta." : "Puntúa cada documento (uno por línea) frente a la consulta."}
          </p>
          <input value={query} onChange={(e) => setQuery(e.target.value)} className={field} aria-label="Consulta" placeholder="Consulta" />
          <textarea value={docs} onChange={(e) => setDocs(e.target.value)} rows={5} className={field} aria-label="Documentos" />
        </div>
      )}
      {(mode === "classify" || mode === "pooling") && (
        <textarea value={single} onChange={(e) => setSingle(e.target.value)} rows={3} className={field} aria-label="Texto" />
      )}

      <div className="flex gap-2">
        <button type="button" onClick={() => void run()} disabled={running || !modelId} className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
          {running ? "Calculando…" : "Calcular"}
        </button>
        {running && (
          <button type="button" onClick={() => abortRef.current?.abort()} className="rounded-md border border-rose-500/50 px-3 py-2 text-sm text-rose-200 hover:bg-rose-500/15">
            Detener
          </button>
        )}
      </div>

      {matrix && (
        <div className="space-y-1" data-testid="similarity">
          <p className="text-xs text-muted-foreground">{matrix.dims} dimensiones · similitud coseno</p>
          <div className="overflow-x-auto">
            <table className="text-xs">
              <tbody>
                {matrix.labels.map((label, i) => (
                  <tr key={i}>
                    <td className="max-w-[18rem] truncate pr-3 text-muted-foreground" title={label}>
                      {i + 1}. {label}
                    </td>
                    {matrix.values[i].map((v, j) => (
                      <td
                        key={j}
                        className="h-8 w-14 text-center font-mono tabular-nums"
                        style={{ background: `hsl(var(--primary) / ${i === j ? 0.08 : Math.max(0, v) * 0.6})` }}
                        title={`${i + 1} ↔ ${j + 1}`}
                      >
                        {v.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
                <tr>
                  <td />
                  {matrix.labels.map((_, j) => (
                    <td key={j} className="text-center text-muted-foreground">
                      {j + 1}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
      {ranked && (
        <ol className="space-y-1.5" data-testid="ranked">
          {ranked.map((r, i) => (
            <li key={i} className="flex items-center gap-3 text-sm">
              <ScoreBar value={r.score} max={Math.max(1, ...ranked.map((x) => x.score))} />
              <span>{r.text}</span>
            </li>
          ))}
        </ol>
      )}
      {classes && (
        <ul className="space-y-1.5">
          {classes.map((c) => (
            <li key={c.label} className="flex items-center gap-3 text-sm">
              <ScoreBar value={c.prob} />
              <span>{c.label}</span>
            </li>
          ))}
        </ul>
      )}
      {raw != null && (
        <details className="text-xs">
          <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Respuesta JSON</summary>
          <pre className="mt-1 max-h-72 overflow-auto rounded-md bg-background p-2">{JSON.stringify(raw, null, 2)}</pre>
        </details>
      )}
    </div>
  )
}
