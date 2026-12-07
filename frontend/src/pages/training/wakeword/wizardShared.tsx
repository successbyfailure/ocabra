import { useState, type Dispatch, type SetStateAction } from "react"
import { Check, X } from "lucide-react"
import type { TrainingOptions } from "@/types"
import type { WakewordConfig, WakewordResources, WakewordSampleSet } from "@/types/wakeword"
import { LAST_WIZARD_STEP, WIZARD_STEPS, type WizardState } from "./wakewordLogic"

export const card = "space-y-3 rounded-lg border border-border p-3"

/** Lo que cada paso del asistente recibe del asistente. */
export interface StepProps {
  state: WizardState
  setState: Dispatch<SetStateAction<WizardState>>
  setConfig: (fn: (c: WakewordConfig) => WakewordConfig) => void
  setSources: (patch: Partial<WakewordConfig["sources"]>) => void
  resources: WakewordResources | null
  sets: WakewordSampleSet[]
  loadSets: () => void
  options: TrainingOptions | null
}

/** Lista editable de frases como chips (Enter o coma para añadir). */
export function ChipInput({
  values,
  onChange,
  placeholder,
  ariaLabel,
  inputId,
}: {
  values: string[]
  onChange: (values: string[]) => void
  placeholder: string
  ariaLabel: string
  inputId?: string
}) {
  const [draft, setDraft] = useState("")
  const add = () => {
    const v = draft.trim().replace(/,$/, "").trim()
    if (v && !values.includes(v)) onChange([...values, v])
    setDraft("")
  }
  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-border bg-background px-2 py-1.5">
      {values.map((v) => (
        <span key={v} className="inline-flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-xs">
          {v}
          <button type="button" aria-label={`Quitar ${v}`} onClick={() => onChange(values.filter((x) => x !== v))} className="text-muted-foreground hover:text-foreground">
            <X size={11} />
          </button>
        </span>
      ))}
      <input
        id={inputId}
        aria-label={ariaLabel}
        className="min-w-32 flex-1 bg-transparent text-sm outline-none"
        value={draft}
        placeholder={placeholder}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={add}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === ",") {
            e.preventDefault()
            add()
          } else if (e.key === "Backspace" && !draft && values.length) {
            onChange(values.slice(0, -1))
          }
        }}
      />
    </div>
  )
}

export function Stepper({ step, maxReachable, onGo }: { step: number; maxReachable: number; onGo: (i: number) => void }) {
  return (
    <ol className="flex flex-wrap items-center gap-1" aria-label="Pasos">
      {WIZARD_STEPS.map((name, i) => {
        const reachable = i <= maxReachable && i <= LAST_WIZARD_STEP
        const state = i === step ? "current" : i < step ? "done" : "todo"
        return (
          <li key={name} className="flex items-center gap-1">
            <button
              type="button"
              disabled={!reachable}
              aria-current={i === step ? "step" : undefined}
              onClick={() => onGo(i)}
              title={i > LAST_WIZARD_STEP ? "Aparece al lanzar el entrenamiento" : undefined}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-50 ${
                state === "current" ? "bg-primary text-primary-foreground" : state === "done" ? "bg-primary/15 text-foreground" : "bg-muted text-muted-foreground"
              }`}
            >
              <span className="flex h-4 w-4 items-center justify-center rounded-full bg-black/20 text-[10px]">
                {state === "done" ? <Check size={10} /> : i + 1}
              </span>
              {name}
            </button>
            {i < WIZARD_STEPS.length - 1 && <span className="text-muted-foreground">›</span>}
          </li>
        )
      })}
    </ol>
  )
}

