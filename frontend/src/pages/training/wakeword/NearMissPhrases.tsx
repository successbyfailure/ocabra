import { useEffect, useState } from "react"
import { Plus, Sparkles, X } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"

const STORAGE = "ocabra.ww.near-phrases."

/** Frases de partida sin LLM: cada palabra suelta y un par de variaciones. */
export function basicNearPhrases(word: string): string[] {
  const words = word.trim().replace(/[¿?¡!.,]/g, "").split(/\s+/).filter(Boolean)
  if (words.length === 0) return []
  const out = words.map((w) => `${w[0].toUpperCase()}${w.slice(1)}.`)
  const last = words[words.length - 1]
  if (words.length > 1) {
    out.push(`${words[0][0].toUpperCase()}${words[0].slice(1)}, pues mira.`)
    out.push(`Hoy viene ${last}.`)
    out.push(`Le he dicho a ${last} que sí.`)
  }
  return out
}

export function loadPhrases(setId: string): string[] | null {
  try {
    const raw = localStorage.getItem(STORAGE + setId)
    const list = raw ? (JSON.parse(raw) as unknown) : null
    return Array.isArray(list) ? list.map(String) : null
  } catch {
    return null
  }
}

/**
 * Lista de frases parecidas que se van a grabar (bloque D del guion): de
 * partida las palabras sueltas y las que sugiere un modelo de oCabra; se
 * pueden quitar y añadir. Se guarda en este navegador por conjunto.
 */
export function NearMissPhrases({
  setId,
  word,
  language,
  onChange,
}: {
  setId: string
  word: string
  language: string
  onChange: (phrases: string[]) => void
}) {
  const [phrases, setPhrases] = useState<string[]>(() => loadPhrases(setId) ?? basicNearPhrases(word))
  const [draft, setDraft] = useState("")
  const [suggesting, setSuggesting] = useState(false)

  useEffect(() => {
    localStorage.setItem(STORAGE + setId, JSON.stringify(phrases))
    onChange(phrases)
  }, [phrases, setId, onChange])

  const suggest = async () => {
    if (!word.trim()) return toast.error("Este conjunto no tiene la palabra: créalo desde el asistente o desde Grabaciones con la palabra escrita.")
    setSuggesting(true)
    try {
      const more = await api.training.wakeword.nearMisses({ phrase: word, language })
      setPhrases((prev) => [...prev, ...more.filter((m) => !prev.some((p) => p.toLowerCase() === m.toLowerCase()))])
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudieron sugerir frases")
    } finally {
      setSuggesting(false)
    }
  }

  return (
    <div className="space-y-2" data-testid="ww-near-phrases">
      <p className="text-xs text-muted-foreground">
        Frases que se parecen a «{word || "la palabra"}» y NO deben activarla. Cada persona dice cada una una vez, con naturalidad. Son igual de importantes que
        las tomas de la palabra.
      </p>
      <ul className="flex flex-wrap gap-1.5">
        {phrases.map((p) => (
          <li key={p} className="inline-flex items-center gap-1 rounded-full border border-border bg-muted/40 px-2.5 py-0.5 text-xs">
            {p}
            <button type="button" onClick={() => setPhrases((prev) => prev.filter((x) => x !== p))} className="text-muted-foreground hover:text-foreground" aria-label={`Quitar ${p}`}>
              <X size={11} />
            </button>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-2">
        <input
          className="min-w-0 flex-1 rounded-md border border-border bg-background px-3 py-1.5 text-sm"
          value={draft}
          placeholder="Otra frase (p. ej. «Oye, Pepa»)"
          aria-label="Frase nueva"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && draft.trim()) {
              setPhrases((prev) => [...prev, draft.trim()])
              setDraft("")
            }
          }}
        />
        <button type="button" disabled={!draft.trim()} onClick={() => { setPhrases((prev) => [...prev, draft.trim()]); setDraft("") }} className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 text-xs hover:bg-muted disabled:opacity-50">
          <Plus size={12} /> Añadir
        </button>
        <button type="button" disabled={suggesting} onClick={() => void suggest()} className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 text-xs hover:bg-muted disabled:opacity-50">
          <Sparkles size={12} /> {suggesting ? "Pensando…" : "Sugerir más"}
        </button>
      </div>
    </div>
  )
}
