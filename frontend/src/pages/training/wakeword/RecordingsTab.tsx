import { useCallback, useEffect, useState } from "react"
import { Home, Mic } from "lucide-react"
import { api } from "@/api/client"
import { SectionCard } from "@/components/common/SectionCard"
import type { WakewordSampleSet } from "@/types/wakeword"
import { SampleSetPanel } from "./SampleSetPanel"

/**
 * Las grabaciones propias, fuera del asistente: conjuntos con la palabra
 * dicha por la familia y con el audio de la casa. Se graban con el
 * navegador o con una placa y se eligen después al entrenar o al mejorar.
 */
export function RecordingsTab() {
  const [sets, setSets] = useState<WakewordSampleSet[]>([])
  const [phrase, setPhrase] = useState("")

  const load = useCallback(async () => {
    setSets(await api.training.wakeword.sampleSets.list().catch(() => [] as WakewordSampleSet[]))
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  return (
    <div className="space-y-4" data-testid="ww-recordings-tab">
      <SectionCard
        icon={Mic}
        title="La palabra dicha por vosotros"
        description="Tomas de cada persona de la casa diciendo la palabra. Es la prueba que de verdad importa: vuestra voz con vuestro micrófono."
      >
        <div className="max-w-sm">
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-rec-phrase">Palabra de los conjuntos nuevos</label>
          <input id="ww-rec-phrase" className="w-full rounded-md border border-border bg-background px-3 py-1.5 text-sm" value={phrase} placeholder="Oye Glados" onChange={(e) => setPhrase(e.target.value)} />
        </div>
        <SampleSetPanel kind="positive" language="es" phrase={phrase.trim()} sets={sets} selected={[]} onSelectedChange={() => undefined} onSetsChanged={() => void load()} selectable={false} />
      </SectionCard>

      <SectionCard
        icon={Home}
        tone="sky"
        title="El audio de la casa"
        description="Ruido normal de donde va a estar la placa, sin decir la palabra. Enseña al modelo lo que no tiene que activarlo."
      >
        <SampleSetPanel kind="ambient" language="es" phrase="" sets={sets} selected={[]} onSelectedChange={() => undefined} onSetsChanged={() => void load()} selectable={false} />
      </SectionCard>
    </div>
  )
}
