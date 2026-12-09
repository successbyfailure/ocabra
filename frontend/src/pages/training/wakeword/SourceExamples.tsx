import { api } from "@/api/client"
import type { WakewordSourceResult } from "@/types/wakeword"

/** Positivas (recall) o casi palabras (false_accept) de una fila de «Acierto por tipo de voz». */
export function isNearMissSource(r: WakewordSourceResult): boolean {
  return r.source === "near_misses" || r.source === "user_near_misses" || (r.recall == null && r.false_accept != null)
}

/**
 * Peores casos de una fuente para escucharlos: positivas con la puntuación
 * más baja (no lo activan o por poco) y casi palabras con la más alta (las
 * que se cuelan), con qué hacer en cada caso.
 */
export function SourceExamples({ jobId, result, cutoff }: { jobId: string; result: WakewordSourceResult; cutoff: number | null }) {
  const examples = result.examples ?? []
  const nearMiss = isNearMissSource(result)
  const fails = (score: number) => (cutoff == null ? null : nearMiss ? score >= cutoff : score < cutoff)
  return (
    <div className="space-y-2 rounded-md bg-muted/30 p-2" data-testid={`ww-examples-${result.source}`}>
      <p className="text-[11px] text-muted-foreground">
        {nearMiss
          ? "Las frases parecidas que más se acercan a activarlo (de más a menos). Si alguna se cuela, añádela como casi palabra con «Cambiar ajustes y reentrenar» o sube el umbral."
          : `Las tomas que peor reconoce (de menos a más). Son voces sintéticas, no se pueden añadir a tus muestras: si suenan como habla la gente de tu casa, graba tus propias tomas en «Mejora el modelo con tu voz» y reentrena, o baja un poco el umbral.`}
        {cutoff != null ? ` Umbral de la prueba: ${Math.round(cutoff * 100)} %.` : ""}
      </p>
      <ul className="max-h-72 space-y-1 overflow-y-auto">
        {examples.map((e) => {
          const bad = fails(e.score)
          return (
            <li key={e.file} className="flex flex-wrap items-center gap-2 text-xs">
              <audio controls preload="none" src={api.training.wakeword.jobs.sampleUrl(jobId, e.file)} className="h-7 max-w-[220px]" />
              <span className={`w-12 text-right font-mono ${bad ? "text-amber-300" : "text-muted-foreground"}`}>{Math.round(e.score * 100)} %</span>
              {bad != null && (
                <span className={bad ? "text-amber-300" : "text-muted-foreground"}>
                  {nearMiss ? (bad ? "se cuela" : "no lo activa") : bad ? "no lo activa" : "por poco"}
                </span>
              )}
              <span className="min-w-0 flex-1 truncate font-mono text-muted-foreground">{e.file.split("/").pop()}</span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
