import { useId, useState, type ReactNode } from "react"
import { Check, Copy, Info } from "lucide-react"
import { toast } from "sonner"

export const inputCls = "w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm"
export const labelCls = "mb-1 flex items-center gap-1 text-xs font-medium text-muted-foreground"

/** Icono «i» con la explicación en el title (y para lectores de pantalla). */
export function Hint({ text }: { text: string }) {
  return (
    <span className="inline-flex cursor-help text-muted-foreground" title={text}>
      <Info size={12} aria-hidden />
      <span className="sr-only">{text}</span>
    </span>
  )
}

/** Etiqueta + control enlazados por id (el control lo recibe como argumento). */
export function Field({
  label,
  hint,
  help,
  className,
  children,
}: {
  label: string
  hint?: string
  help?: ReactNode
  className?: string
  children: (id: string) => ReactNode
}) {
  const id = useId()
  return (
    <div className={className}>
      <label className={labelCls} htmlFor={id}>
        {label}
        {hint && <Hint text={hint} />}
      </label>
      {children(id)}
      {help && <p className="mt-0.5 text-[11px] text-muted-foreground">{help}</p>}
    </div>
  )
}

export function NumberField({
  label,
  value,
  onChange,
  hint,
  help,
  min,
  max,
  step,
  placeholder,
  className,
}: {
  label: string
  value: number | null
  onChange: (v: number | null) => void
  hint?: string
  help?: ReactNode
  min?: number
  max?: number
  step?: number
  placeholder?: string
  className?: string
}) {
  return (
    <Field label={label} hint={hint} help={help} className={className}>
      {(id) => (
        <input
          id={id}
          type="number"
          className={inputCls}
          min={min}
          max={max}
          step={step}
          placeholder={placeholder}
          value={value ?? ""}
          onChange={(e) => {
            const raw = e.target.value
            if (raw === "") return onChange(null)
            const n = Number(raw)
            if (Number.isFinite(n)) onChange(n)
          }}
        />
      )}
    </Field>
  )
}

/** Fracción 0–1 que el usuario ve y edita como porcentaje. */
export function PercentField({
  label,
  value,
  onChange,
  hint,
  help,
  max = 100,
  step = 5,
  className,
}: {
  label: string
  value: number
  onChange: (fraction: number) => void
  hint?: string
  help?: ReactNode
  max?: number
  step?: number
  className?: string
}) {
  return (
    <Field label={label} hint={hint} help={help} className={className}>
      {(id) => (
        <div className="flex items-center gap-1">
          <input
            id={id}
            type="number"
            min={0}
            max={max}
            step={step}
            className={inputCls}
            value={toPercent(value)}
            onChange={(e) => {
              const n = Number(e.target.value)
              if (Number.isFinite(n)) onChange(fromPercent(Math.max(0, Math.min(max, n))))
            }}
          />
          <span className="text-sm text-muted-foreground">%</span>
        </div>
      )}
    </Field>
  )
}

export function toPercent(fraction: number): number {
  return Math.round(fraction * 1000) / 10
}

export function fromPercent(percent: number): number {
  return Math.round(percent * 10) / 1000
}

export function Toggle({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <label className="flex items-start gap-2 text-sm">
      <input type="checkbox" className="mt-1" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{children}</span>
    </label>
  )
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false)
  return (
    <button
      type="button"
      onClick={() =>
        void navigator.clipboard
          .writeText(text)
          .then(() => {
            setDone(true)
            window.setTimeout(() => setDone(false), 1500)
          })
          .catch(() => toast.error("No se pudo copiar"))
      }
      className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
    >
      {done ? <Check size={12} /> : <Copy size={12} />} {label}
    </button>
  )
}
