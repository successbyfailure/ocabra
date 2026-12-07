import type { ApiKeyRequestClass } from "@/types"

export const REQUEST_CLASSES: { value: ApiKeyRequestClass; label: string; hint: string }[] = [
  { value: "interactive", label: "Interactiva", hint: "Para apps y personas: turno normal y puede cargar modelos haciendo sitio." },
  {
    value: "background",
    label: "De fondo: cede el turno a los usuarios y no expulsa modelos",
    hint: "Para lotes y trabajos largos: espera si hay tráfico interactivo del mismo modelo y solo carga modelos en VRAM libre; mientras tanto responde 503 «background_waiting» con Retry-After.",
  },
]

export function requestClassLabel(value: ApiKeyRequestClass | null | undefined): string {
  return value === "background" ? "De fondo" : "Interactiva"
}

/** Selector de la clase de petición de una API key (contrato A de la segunda tanda). */
export function RequestClassPicker({ value, onChange, name = "request-class" }: { value: ApiKeyRequestClass; onChange: (v: ApiKeyRequestClass) => void; name?: string }) {
  return (
    <fieldset className="block text-sm">
      <legend className="mb-2 text-muted-foreground">Tipo de uso</legend>
      <div className="space-y-1.5">
        {REQUEST_CLASSES.map((opt) => (
          <label key={opt.value} className="flex items-start gap-2">
            <input type="radio" name={name} checked={value === opt.value} onChange={() => onChange(opt.value)} className="mt-1 accent-primary" />
            <span>
              {opt.label}
              <span className="block text-xs text-muted-foreground">{opt.hint}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}
