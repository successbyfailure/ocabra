// Edición de recetas de dataset como formulario: se derivan los campos del
// JSON de la receta (las de serie de GET /ocabra/training/recipes) y se
// modifica solo lo que se toca; lo que el formulario no sabe pintar se
// conserva tal cual (y se puede editar en «Avanzado: JSON»).

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json }
export type JsonObject = { [key: string]: Json }

export function isObject(v: unknown): v is JsonObject {
  return typeof v === "object" && v !== null && !Array.isArray(v)
}

/** Copia con ``value`` en ``path`` (sin tocar el original). */
export function setAt<T extends Json>(root: T, path: (string | number)[], value: Json): T {
  if (!path.length) return value as T
  const [head, ...rest] = path
  if (Array.isArray(root)) {
    const copy = [...root]
    copy[head as number] = setAt((root[head as number] ?? null) as Json, rest, value)
    return copy as T
  }
  const obj: JsonObject = isObject(root) ? root : {}
  return { ...obj, [head]: setAt((obj[head as string] ?? null) as Json, rest, value) } as T
}

/** Objeto cuyos valores son todos números: cupos por categoría, pesos… */
export function isNumberMap(v: unknown): v is Record<string, number> {
  return isObject(v) && Object.keys(v).length > 0 && Object.values(v).every((x) => typeof x === "number")
}

/** Objeto plano de escalares (opciones de normalización, descontaminación…). */
export function isScalarMap(v: unknown): v is Record<string, string | number | boolean | null> {
  return isObject(v) && Object.values(v).every((x) => x === null || ["string", "number", "boolean"].includes(typeof x))
}

/** Suma de los cupos (para enseñar el total). */
export function quotaTotal(map: Record<string, number> | null | undefined): number {
  return Object.values(map ?? {}).reduce((a, n) => a + (Number.isFinite(n) ? n : 0), 0)
}

/** Textos para las claves conocidas de las recetas; las demás se enseñan tal cual. */
export const RECIPE_LABELS: Record<string, { label: string; hint?: string }> = {
  name: { label: "Nombre de la receta" },
  description: { label: "Descripción" },
  seed: { label: "Semilla", hint: "Fija el sorteo de ejemplos: con la misma semilla sale el mismo dataset." },
  eval_fraction: { label: "Reservado para evaluar", hint: "Parte de los ejemplos que no se entrenan y sirven para medir la loss de evaluación." },
  version: { label: "Versión" },
  strip_reasoning: { label: "Quitar el razonamiento", hint: "Borra el «pensamiento» de las respuestas de las fuentes." },
  keep_reasoning: { label: "Conservar el razonamiento", hint: "Mantiene el «pensamiento» para que el LoRA aprenda también el modo pensando." },
  drop_tool_call_preamble: { label: "Quitar el texto antes de una llamada", hint: "Elimina lo que el asistente escribe antes de llamar a una herramienta." },
  max_approx_tokens: { label: "Tokens máximos por ejemplo", hint: "Los ejemplos más largos se descartan." },
  enabled: { label: "Activada" },
  bfcl_commit: { label: "Versión de BFCL", hint: "Commit del benchmark BFCL contra el que se descontamina." },
  ngram: { label: "N-grama de texto", hint: "Longitud de los fragmentos que, si coinciden con BFCL, descartan el ejemplo." },
  exact_min_tokens: { label: "Mínimo de tokens para coincidencia exacta" },
  function_set_ngram: { label: "N-grama de funciones" },
  max_rows: { label: "Filas máximas", hint: "Cuántas filas leer de la fuente; vacío = todas." },
  weight: { label: "Peso", hint: "Probabilidad relativa de coger ejemplos de esta fuente (por categoría si es una tabla)." },
  only_listed_categories: { label: "Solo las categorías de la tabla", hint: "Ignora las categorías de la fuente que no tengan cupo propio." },
}

export function recipeLabel(key: string): string {
  return RECIPE_LABELS[key]?.label ?? key.replace(/_/g, " ")
}

const CATEGORY_LABELS: Record<string, string> = {
  parallel: "llamadas en paralelo",
  single: "una llamada",
  multi_step: "varios pasos",
  multi_turn: "varios turnos",
  ask_missing: "preguntar lo que falta",
  cannot: "no se puede",
  no_call: "no llamar",
  no_tools: "sin herramientas",
  agent: "agente",
  default: "resto",
}

export function categoryLabel(key: string): string {
  return CATEGORY_LABELS[key] ? `${key} (${CATEGORY_LABELS[key]})` : key
}
