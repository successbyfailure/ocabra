import { useEffect, useState } from "react"
import { Plus, RotateCcw, Trash2 } from "lucide-react"
import { Hint, PercentField, inputCls, labelCls } from "./common/fields"
import {
  RECIPE_LABELS,
  categoryLabel,
  isNumberMap,
  isObject,
  isScalarMap,
  quotaTotal,
  recipeLabel,
  setAt,
  type Json,
  type JsonObject,
} from "./recipeLogic"

const TOP_HANDLED = new Set(["name", "description", "seed", "eval_fraction", "categories", "sources"])

function ScalarInput({ name, value, onChange }: { name: string; value: string | number | boolean | null; onChange: (v: Json) => void }) {
  const id = `rf-${name}-${Math.abs(hash(name))}`
  const hint = RECIPE_LABELS[name]?.hint
  if (typeof value === "boolean") {
    return (
      <label className="flex items-center gap-2 text-xs">
        <input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} />
        {recipeLabel(name)}
        {hint && <Hint text={hint} />}
      </label>
    )
  }
  return (
    <div>
      <label className={labelCls} htmlFor={id}>
        {recipeLabel(name)}
        {hint && <Hint text={hint} />}
      </label>
      <input
        id={id}
        type={typeof value === "number" || value === null ? "number" : "text"}
        className={inputCls}
        value={value ?? ""}
        placeholder={value === null ? "sin límite" : undefined}
        onChange={(e) => {
          if (typeof value === "string") return onChange(e.target.value)
          if (e.target.value === "") return onChange(null)
          const n = Number(e.target.value)
          if (Number.isFinite(n)) onChange(n)
        }}
      />
    </div>
  )
}

function hash(s: string): number {
  let h = 0
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) | 0
  return h
}

/** Tabla «categoría → número» editable (cupos, pesos, máximos por categoría). */
function NumberMapEditor({
  value,
  onChange,
  caption,
  categories,
}: {
  value: Record<string, number>
  onChange: (v: Record<string, number>) => void
  caption: string
  categories: string[]
}) {
  const missing = categories.filter((c) => !(c in value))
  return (
    <div>
      <p className={labelCls}>{caption}</p>
      <div className="grid gap-1 sm:grid-cols-2">
        {Object.entries(value).map(([k, n]) => (
          <div key={k} className="flex items-center gap-1 text-xs">
            <label className="w-48 truncate text-muted-foreground" htmlFor={`nm-${caption}-${k}`} title={categoryLabel(k)}>{categoryLabel(k)}</label>
            <input
              id={`nm-${caption}-${k}`}
              type="number"
              className="w-24 rounded-md border border-border bg-background px-1.5 py-1 text-xs"
              value={n}
              onChange={(e) => {
                const v = Number(e.target.value)
                if (Number.isFinite(v)) onChange({ ...value, [k]: v })
              }}
            />
            <button type="button" aria-label={`Quitar ${k}`} onClick={() => onChange(Object.fromEntries(Object.entries(value).filter(([x]) => x !== k)))} className="rounded p-1 text-muted-foreground hover:bg-muted">
              <Trash2 size={11} />
            </button>
          </div>
        ))}
      </div>
      {missing.length > 0 && (
        <div className="mt-1 flex flex-wrap gap-1">
          {missing.map((c) => (
            <button key={c} type="button" onClick={() => onChange({ ...value, [c]: 0 })} className="inline-flex items-center gap-0.5 rounded border border-dashed border-border px-1.5 py-0.5 text-[11px] text-muted-foreground hover:bg-muted">
              <Plus size={10} /> {c}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

/**
 * Formulario de una receta de dataset: general, cupos por categoría, opciones
 * (normalización, descontaminación…) y fuentes. ``onChange`` recibe la receta
 * entera; lo que no se pinta se conserva.
 */
export function RecipeForm({ recipe, onChange, original }: { recipe: JsonObject; onChange: (r: JsonObject) => void; original?: JsonObject | null }) {
  const set = (path: (string | number)[], value: Json) => onChange(setAt(recipe, path, value))
  const categories = isNumberMap(recipe.categories) ? recipe.categories : null
  const catKeys = Object.keys(categories ?? {})
  const sources = Array.isArray(recipe.sources) ? (recipe.sources.filter(isObject) as JsonObject[]) : []
  const removed = (Array.isArray(original?.sources) ? (original.sources.filter(isObject) as JsonObject[]) : []).filter(
    (o) => !sources.some((s) => s.id === o.id),
  )
  const sections = Object.entries(recipe).filter(([k, v]) => !TOP_HANDLED.has(k) && isScalarMap(v) && Object.keys(v as object).length > 0)

  return (
    <div className="space-y-4" data-testid="recipe-form">
      <div className="grid gap-3 sm:grid-cols-2">
        {typeof recipe.description === "string" && (
          <div className="sm:col-span-2">
            <label className={labelCls} htmlFor="rf-description">{recipeLabel("description")}</label>
            <textarea id="rf-description" className={`${inputCls} h-16`} value={recipe.description} onChange={(e) => set(["description"], e.target.value)} />
          </div>
        )}
        {typeof recipe.seed === "number" && <ScalarInput name="seed" value={recipe.seed} onChange={(v) => set(["seed"], v)} />}
        {typeof recipe.eval_fraction === "number" && (
          <PercentField label={recipeLabel("eval_fraction")} hint={RECIPE_LABELS.eval_fraction.hint} max={50} step={0.5} value={recipe.eval_fraction} onChange={(v) => set(["eval_fraction"], v)} />
        )}
      </div>

      {categories && (
        <fieldset className="rounded-md border border-border p-3">
          <legend className="px-1 text-sm font-medium">Cupos por categoría · total {quotaTotal(categories).toLocaleString()} ejemplos</legend>
          <NumberMapEditor caption="Ejemplos de cada tipo en el dataset final" value={categories} onChange={(v) => set(["categories"], v)} categories={[]} />
        </fieldset>
      )}

      {sections.map(([key, value]) => (
        <fieldset key={key} className="rounded-md border border-border p-3">
          <legend className="px-1 text-sm font-medium">{key === "normalize" ? "Normalización" : key === "decontam" ? "Descontaminación (BFCL)" : recipeLabel(key)}</legend>
          <div className="grid gap-2 sm:grid-cols-2">
            {Object.entries(value as Record<string, string | number | boolean | null>).map(([k, v]) => (
              <ScalarInput key={k} name={k} value={v} onChange={(nv) => set([key, k], nv)} />
            ))}
          </div>
        </fieldset>
      ))}

      {Array.isArray(recipe.sources) && (
        <fieldset className="space-y-2 rounded-md border border-border p-3">
          <legend className="px-1 text-sm font-medium">Fuentes ({sources.length})</legend>
          {sources.map((src, i) => {
            const index = (recipe.sources as Json[]).indexOf(src)
            return (
              <div key={String(src.id ?? i)} className="space-y-2 rounded-md bg-muted/20 p-2" data-testid={`recipe-source-${String(src.id ?? i)}`}>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="text-xs">
                    <p className="font-medium">{String(src.id ?? `fuente ${i + 1}`)}</p>
                    <p className="text-muted-foreground">
                      {src.repo ? String(src.repo) : "local"}
                      {src.license ? ` · licencia ${String(src.license)}` : ""}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => set(["sources"], (recipe.sources as Json[]).filter((_, j) => j !== index))}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-0.5 text-xs hover:bg-muted"
                  >
                    <Trash2 size={11} /> Quitar
                  </button>
                </div>
                <div className="grid gap-2 sm:grid-cols-3">
                  {"max_rows" in src && (src.max_rows === null || typeof src.max_rows === "number") && (
                    <ScalarInput name="max_rows" value={src.max_rows as number | null} onChange={(v) => set(["sources", index, "max_rows"], v)} />
                  )}
                  {typeof src.weight === "number" && <ScalarInput name="weight" value={src.weight} onChange={(v) => set(["sources", index, "weight"], v)} />}
                  {typeof src.only_listed_categories === "boolean" && (
                    <div className="flex items-end">
                      <ScalarInput name="only_listed_categories" value={src.only_listed_categories} onChange={(v) => set(["sources", index, "only_listed_categories"], v)} />
                    </div>
                  )}
                </div>
                {isNumberMap(src.weight) && (
                  <NumberMapEditor caption="Peso por categoría" value={src.weight} onChange={(v) => set(["sources", index, "weight"], v)} categories={[...catKeys, "default"]} />
                )}
                {isNumberMap(src.max_per_category) && (
                  <NumberMapEditor caption="Máximo por categoría" value={src.max_per_category} onChange={(v) => set(["sources", index, "max_per_category"], v)} categories={catKeys} />
                )}
              </div>
            )
          })}
          {removed.length > 0 && (
            <div className="flex flex-wrap items-center gap-1 text-xs">
              <span className="text-muted-foreground">Quitadas:</span>
              {removed.map((r) => (
                <button key={String(r.id)} type="button" onClick={() => set(["sources"], [...(recipe.sources as Json[]), r])} className="inline-flex items-center gap-1 rounded border border-dashed border-border px-1.5 py-0.5 hover:bg-muted">
                  <RotateCcw size={10} /> {String(r.id)}
                </button>
              ))}
            </div>
          )}
          <p className="text-[11px] text-muted-foreground">Cómo se lee cada fuente (ficheros, filtros, normalizador) solo se cambia en «Avanzado: JSON».</p>
        </fieldset>
      )}
    </div>
  )
}

/** Receta con conmutador entre formulario y JSON (si el JSON no es válido, se queda en JSON). */
export function RecipeEditor({ recipe, onChange, original }: { recipe: JsonObject; onChange: (r: JsonObject) => void; original?: JsonObject | null }) {
  const [mode, setMode] = useState<"form" | "json">("form")
  const [text, setText] = useState(() => JSON.stringify(recipe, null, 2))
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (mode === "form") setText(JSON.stringify(recipe, null, 2))
  }, [recipe, mode])

  return (
    <div className="space-y-2">
      <label className="flex items-center gap-2 text-xs">
        <input
          type="checkbox"
          checked={mode === "json"}
          onChange={(e) => {
            if (e.target.checked) {
              setText(JSON.stringify(recipe, null, 2))
              setMode("json")
            } else if (!error) setMode("form")
          }}
        />
        Avanzado: JSON
      </label>
      {mode === "form" ? (
        <RecipeForm recipe={recipe} onChange={onChange} original={original} />
      ) : (
        <>
          <textarea
            aria-label="Receta en JSON"
            className="h-72 w-full rounded-md border border-border bg-background p-2 font-mono text-xs"
            value={text}
            spellCheck={false}
            onChange={(e) => {
              setText(e.target.value)
              try {
                const parsed = JSON.parse(e.target.value) as unknown
                if (!isObject(parsed)) throw new Error("La receta tiene que ser un objeto")
                setError(null)
                onChange(parsed)
              } catch (err) {
                setError(err instanceof Error ? err.message : "JSON no válido")
              }
            }}
          />
          {error && <p className="text-xs text-red-300">JSON no válido: {error}. Corrígelo para volver al formulario o crear el dataset.</p>}
        </>
      )}
    </div>
  )
}
