import { Info } from "lucide-react"
import { SampleSetPanel } from "../SampleSetPanel"
import { PercentField } from "../../common/fields"
import { card, type StepProps } from "../wizardShared"

export function StepSamples({ state, setSources, setConfig, sets, loadSets }: StepProps) {
  const cfg = state.config
  return (
      <div className="space-y-4">
        <p className="flex items-start gap-1.5 rounded-md bg-primary/10 p-2 text-sm">
          <Info size={15} className="mt-0.5 shrink-0 text-primary" />
          Recomendado: entre 50 y 200 tomas de varias personas de la casa. Una parte se reserva para medir el acierto con
          vuestras voces reales.
        </p>
        <div className="grid gap-4 xl:grid-cols-2">
          <div className={card}>
            <h3 className="font-medium">Tus grabaciones de «{state.wakeWord || "la palabra"}»</h3>
            <SampleSetPanel
              kind="positive"
              language={state.language}
              phrase={state.wakeWord.trim()}
              sets={sets}
              selected={cfg.sources.user_sets}
              onSelectedChange={(user_sets) => setSources({ user_sets })}
              onSetsChanged={loadSets}
            />
            <PercentField
              className="w-56"
              label="Parte reservada para la prueba"
              max={80}
              value={cfg.sources.user_holdout_share}
              onChange={(user_holdout_share) => setSources({ user_holdout_share })}
              hint="Esas tomas no se usan al entrenar: miden el acierto con vuestras voces reales."
            />
          </div>
          <div className={card}>
            <h3 className="font-medium">Frases parecidas que NO deben activarla</h3>
            <p className="text-xs text-muted-foreground">
              «Oye, Pepa», «Hoy viene Pepe», «Oye, pepino»… dichas por vosotros. Se entrenan como casi palabras (con más peso que las
              sintéticas: son vuestra voz) y una parte se reserva para medir con cuántas se activaría.
            </p>
            <SampleSetPanel
              kind="near_miss"
              language={state.language}
              phrase={state.wakeWord.trim()}
              sets={sets}
              selected={cfg.negatives.near_miss_sets ?? []}
              onSelectedChange={(near_miss_sets) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, near_miss_sets } }))}
              onSetsChanged={loadSets}
            />
          </div>
          <div className={card}>
            <h3 className="font-medium">Audio de la casa (sin la palabra)</h3>
            <p className="text-xs text-muted-foreground">
              Para medir falsas activaciones: minutos de conversación, tele o cocina grabados donde va a estar el aparato. Se
              usan como negativos y para calcular cuántas veces por hora se activaría sin querer.
            </p>
            <SampleSetPanel
              kind="ambient"
              language={state.language}
              phrase=""
              sets={sets}
              selected={cfg.negatives.ambient_sets}
              onSelectedChange={(ambient_sets) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, ambient_sets } }))}
              onSetsChanged={loadSets}
            />
          </div>
        </div>
      </div>
  )
}
