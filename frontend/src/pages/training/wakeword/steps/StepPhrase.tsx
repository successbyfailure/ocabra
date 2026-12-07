import { useMemo, useState } from "react"
import { AlertTriangle, Loader2, Wand2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { WakewordPreviewRequest } from "@/types/wakeword"
import { Field, inputCls, labelCls } from "../../common/fields"
import { PreviewStrip } from "../PreviewStrip"
import { LANGUAGES } from "../wakewordFormat"
import { phraseWarnings } from "../wakewordLogic"
import { ChipInput, type StepProps } from "../wizardShared"

/** Junta sugerencias nuevas con las que ya hay, sin repetir ni incluir la propia frase. */
export function mergeSuggestions(current: string[], suggestions: string[], phrase: string): string[] {
  const own = phrase.trim().toLowerCase()
  const seen = new Set(current.map((x) => x.toLowerCase()))
  const out = [...current]
  for (const s of suggestions) {
    const v = s.trim()
    const k = v.toLowerCase()
    if (!v || k === own || seen.has(k)) continue
    seen.add(k)
    out.push(v)
  }
  return out
}

export function StepPhrase({
  state,
  setState,
  setConfig,
  resources,
  setWakeWord,
  onNearTouched,
}: StepProps & { setWakeWord: (v: string) => void; onNearTouched: () => void }) {
  const cfg = state.config
  const [suggesting, setSuggesting] = useState(false)
  const previewBase = { phrase: state.wakeWord.trim(), language: state.language }
  const languages = useMemo(() => {
    const extra = (resources?.languages ?? []).filter((c) => !LANGUAGES.some((l) => l.code === c)).map((c) => ({ code: c, label: c }))
    return [...LANGUAGES, ...extra]
  }, [resources])

  const suggest = async () => {
    setSuggesting(true)
    try {
      const suggestions = await api.training.wakeword.nearMisses({ phrase: state.wakeWord.trim(), language: state.language })
      const next = mergeSuggestions(cfg.adversarial_phrases, suggestions, state.wakeWord)
      onNearTouched()
      setConfig((c) => ({ ...c, adversarial_phrases: next }))
      const added = next.length - cfg.adversarial_phrases.length
      toast.success(added ? `${added} casi palabra${added === 1 ? "" : "s"} añadida${added === 1 ? "" : "s"}` : "No hay sugerencias nuevas")
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudieron pedir sugerencias")
    } finally {
      setSuggesting(false)
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="space-y-3">
        <div>
          <label className={labelCls} htmlFor="ww-phrase">Palabra o frase de activación</label>
          <input id="ww-phrase" className={`${inputCls} text-base`} value={state.wakeWord} onChange={(e) => setWakeWord(e.target.value)} placeholder="oye cabra" autoFocus />
        </div>
        {phraseWarnings(state.wakeWord).map((w) => (
          <p key={w} className="flex items-start gap-1.5 text-xs text-amber-300">
            <AlertTriangle size={13} className="mt-0.5 shrink-0" /> {w}
          </p>
        ))}
        <div>
          <span className={labelCls}>Idioma</span>
          <StyledSelect
            value={state.language}
            onValueChange={(language) => setState((s) => ({ ...s, language }))}
            className="w-full"
            options={languages.map((l) => ({ value: l.code, label: l.code === "es" ? l.label : `${l.label} (experimental)` }))}
          />
          {state.language !== "es" && (
            <p className="mt-1 text-xs text-muted-foreground">Solo el español está probado; en otros idiomas hay menos voces y corpus.</p>
          )}
        </div>
        <PreviewStrip
          label="Escuchar"
          disabled={!state.wakeWord.trim()}
          requests={() => {
            // Piper sin «voice»: el backend usa las voces Piper instaladas en oCabra.
            const reqs: WakewordPreviewRequest[] = [{ ...previewBase, source: "piper", count: 2 }]
            const engine = resources?.cloneEngines[0]
            if (engine) reqs.push({ ...previewBase, source: "clone", engine: engine.modelId, count: 2 })
            return reqs
          }}
        />
      </div>
      <div className="space-y-3">
        <Field label="Variantes de pronunciación" help="Cómo la dice la gente de verdad (seseo, «oshe», sin la «e»…). Las voces sintéticas las leerán también.">
          {(id) => (
            <ChipInput ariaLabel="Añadir variante" values={state.variants} onChange={(variants) => setState((s) => ({ ...s, variants }))} placeholder="oshe cabra" inputId={id} />
          )}
        </Field>
        <div>
          <div className="flex items-end justify-between gap-2">
            <span className={labelCls}>Casi palabras (no deben activarlo)</span>
            <button
              type="button"
              disabled={!state.wakeWord.trim() || suggesting}
              onClick={() => void suggest()}
              className="mb-1 inline-flex items-center gap-1 rounded-md border border-border px-2 py-0.5 text-xs hover:bg-muted disabled:opacity-50"
              title="Pide a un modelo de lenguaje de oCabra frases que suenen parecido"
            >
              {suggesting ? <Loader2 size={11} className="animate-spin" /> : <Wand2 size={11} />} Sugerir más
            </button>
          </div>
          <ChipInput
            ariaLabel="Añadir casi palabra"
            values={cfg.adversarial_phrases}
            onChange={(adversarial_phrases) => {
              onNearTouched()
              setConfig((c) => ({ ...c, adversarial_phrases }))
            }}
            placeholder="oye cobra"
          />
          <p className="mt-1 text-xs text-muted-foreground">
            Frases que suenan parecido y se dicen en casa: el modelo aprende a no activarse con ellas. Las primeras salen de la
            frase; «Sugerir más» pide otras a un modelo de lenguaje.
          </p>
        </div>
      </div>
    </div>
  )
}
