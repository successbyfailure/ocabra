import { useCallback, useEffect, useState } from "react"
import { Ban, Home, ListChecks, Mic, Zap } from "lucide-react"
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
        icon={ListChecks}
        tone="emerald"
        title="El guion de grabación"
        description="Lo que más mejora un modelo, en orden. Cada persona de la casa hace los bloques A, B y D; con una sola voz el modelo aprende poco."
      >
        <ol className="grid gap-2 text-sm md:grid-cols-2">
          <li className="rounded-md border border-border p-2.5"><strong>A · De cerca (1 m)</strong>: la palabra 10 veces variando el tono (normal, como pregunta, deprisa, cansado, llamando).</li>
          <li className="rounded-md border border-border p-2.5"><strong>B · De lejos (3 m)</strong>: 7 veces normal y 3 un poco más alto, como desde otra parte de la habitación.</li>
          <li className="rounded-md border border-border p-2.5"><strong>D · Frases parecidas</strong>: cada una una vez, con naturalidad. Igual de importantes que A y B.</li>
          <li className="rounded-md border border-border p-2.5"><strong>E · El ruido de la casa</strong>: 15–30 minutos de vida normal donde va a estar el aparato, mejor con la propia placa.</li>
          <li className="rounded-md border border-border p-2.5 text-muted-foreground"><strong>F · Susurrando</strong> (opcional): 5 veces.</li>
          <li className="flex items-start gap-1.5 rounded-md border border-border p-2.5 text-muted-foreground">
            <Zap size={14} className="mt-0.5 shrink-0 text-amber-300" />
            <span><strong>«Oye Pepe, enciende la luz»</strong> no se graba para entrenar (el modelo aprende con la palabra al final): pruébalo en directo desde Placas.</span>
          </li>
        </ol>
        <p className="text-xs text-muted-foreground">Con una placa, mejor grabar con ella: es el micrófono que escuchará la palabra. Calibra antes su ganancia.</p>
      </SectionCard>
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
        icon={Ban}
        tone="rose"
        title="Frases parecidas que NO deben activarla"
        description="«Oye, Pepa», «Hoy viene Pepe», «Oye, pepino»… dichas por vosotros. Se entrenan como casi palabras y una parte se reserva para medir con cuántas se activaría."
      >
        <SampleSetPanel kind="near_miss" language="es" phrase={phrase.trim()} sets={sets} selected={[]} onSelectedChange={() => undefined} onSetsChanged={() => void load()} selectable={false} />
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
