import { AlertTriangle } from "lucide-react"
import { LicenseBadge, formatBytes, languageLabel } from "../wakewordFormat"
import { Toggle } from "../../common/fields"
import { card, type StepProps } from "../wizardShared"

export function StepNegatives({ state, setConfig, resources }: StepProps) {
  const cfg = state.config
  return (
      <div className="space-y-3">
        <div className={card}>
          <Toggle checked={cfg.negatives.official} onChange={(official) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, official } }))}>
            <span className="font-medium">Negativos oficiales de microWakeWord</span>
            <span className="block text-xs text-muted-foreground">Habla, fiestas y ruido ya procesados (~18 GB, se descargan una vez).</span>
          </Toggle>
          <Toggle checked={cfg.negatives.speech_language} onChange={(speech_language) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, speech_language } }))}>
            <span className="font-medium">Habla en {languageLabel(state.language).toLowerCase()}</span>
            <span className="block text-xs text-muted-foreground">Frases reales del idioma que no deben activarlo; también sirven para medir las falsas activaciones por hora.</span>
          </Toggle>
          <p className="text-xs text-muted-foreground">
            Audio de la casa seleccionado: {cfg.negatives.ambient_sets.length} conjunto{cfg.negatives.ambient_sets.length === 1 ? "" : "s"} ·
            casi palabras: {cfg.adversarial_phrases.length}
          </p>
        </div>

        {(resources?.library ?? []).some((i) => i.nonCommercial) && (
          <p className="flex items-start gap-1.5 rounded-md bg-amber-500/10 p-2 text-xs text-amber-200">
            <AlertTriangle size={13} className="mt-0.5 shrink-0" />
            Algunos conjuntos son de uso no comercial (CC BY-NC o de investigación): un modelo entrenado con ellos no debería
            venderse ni integrarse en un producto comercial.
          </p>
        )}

        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full text-xs">
            <thead className="bg-muted/30 text-left text-muted-foreground">
              <tr>
                <th className="px-2 py-1.5">Conjunto</th>
                <th className="px-2 py-1.5">Uso</th>
                <th className="px-2 py-1.5">Tamaño</th>
                <th className="px-2 py-1.5">Descargado</th>
                <th className="px-2 py-1.5">Licencia</th>
              </tr>
            </thead>
            <tbody>
              {(resources?.library ?? []).map((item) => (
                <tr key={`${item.kind}-${item.id}`} className="border-t border-border">
                  <td className="px-2 py-1.5">
                    {item.name}
                    {item.description && <span className="block text-muted-foreground">{item.description}</span>}
                  </td>
                  <td className="px-2 py-1.5 text-muted-foreground">{item.kind ?? "—"}</td>
                  <td className="px-2 py-1.5">{formatBytes(item.sizeBytes)}</td>
                  <td className="px-2 py-1.5">{item.cached == null ? "—" : item.cached ? "Sí" : "Se descargará"}</td>
                  <td className="px-2 py-1.5">
                    <LicenseBadge license={item.license} nonCommercial={item.nonCommercial} />
                    {item.nonCommercial && <span className="ml-1 text-amber-300">no comercial</span>}
                  </td>
                </tr>
              ))}
              {resources && !resources.library.length && (
                <tr>
                  <td colSpan={5} className="px-2 py-3 text-center text-muted-foreground">El catálogo no lista negativos.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
  )
}
