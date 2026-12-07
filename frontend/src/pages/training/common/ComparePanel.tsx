import { X } from "lucide-react"
import { CurveChart, JOB_COLORS, type CurveSeries } from "./CurveChart"

/** Comparación de 2–3 trabajos del mismo tipo: curvas superpuestas y tabla de métricas. */
export function ComparePanel({
  names,
  series,
  rows,
  onClose,
  note,
}: {
  names: string[]
  series: CurveSeries[]
  rows: [string, string[]][]
  onClose: () => void
  note?: string
}) {
  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="compare-panel">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="font-semibold">Comparar {names.length} trabajos</h3>
          {note && <p className="text-xs text-muted-foreground">{note}</p>}
        </div>
        <button type="button" onClick={onClose} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
          <X size={12} /> Cerrar comparación
        </button>
      </div>
      {names.length < 2 ? (
        <p className="text-sm text-muted-foreground">Marca al menos dos trabajos en la lista (hasta tres).</p>
      ) : (
        <>
          <CurveChart series={series} height={240} />
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th className="px-2 py-1" />
                  {names.map((n, i) => (
                    <th key={`${n}-${i}`} className="px-2 py-1">
                      <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: JOB_COLORS[i % JOB_COLORS.length] }} />
                      {n}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map(([label, values]) => {
                  const differs = new Set(values).size > 1
                  return (
                    <tr key={label} className="border-t border-border/50">
                      <th scope="row" className="px-2 py-1 text-left font-normal text-muted-foreground">{label}</th>
                      {values.map((v, i) => (
                        <td key={i} className={`px-2 py-1 font-mono ${differs ? "text-foreground" : "text-muted-foreground"}`}>{v}</td>
                      ))}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
