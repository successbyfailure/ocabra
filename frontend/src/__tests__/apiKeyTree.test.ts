import { describe, expect, it } from "vitest"
import { keySubtreeIds, orderKeysAsTree } from "@/lib/apiKeyTree"

const k = (id: string, parentKeyId: string | null = null) => ({ id, parentKeyId })

describe("orderKeysAsTree", () => {
  it("pone cada madre seguida de su descendencia, con profundidad y recuento", () => {
    // Orden de la API: más nuevas primero; las hijas pueden venir antes que la madre.
    const keys = [k("c2", "root"), k("other"), k("g1", "c1"), k("c1", "root"), k("root")]
    const rows = orderKeysAsTree(keys)
    expect(rows.map((r) => [r.key.id, r.depth])).toEqual([
      ["other", 0],
      ["root", 0],
      ["c2", 1],
      ["c1", 1],
      ["g1", 2],
    ])
    expect(rows.find((r) => r.key.id === "root")?.descendants).toBe(3)
    expect(rows.find((r) => r.key.id === "c1")?.descendants).toBe(1)
  })

  it("trata como raíz a una hija cuya madre no está en la lista", () => {
    const rows = orderKeysAsTree([k("orphan", "gone"), k("a")])
    expect(rows.map((r) => [r.key.id, r.depth])).toEqual([
      ["orphan", 0],
      ["a", 0],
    ])
  })

  it("no pierde claves ni se cuelga con un ciclo", () => {
    const rows = orderKeysAsTree([k("a", "b"), k("b", "a")])
    expect(rows.map((r) => r.key.id).sort()).toEqual(["a", "b"])
  })
})

describe("keySubtreeIds", () => {
  it("devuelve la clave y toda su descendencia", () => {
    const keys = [k("root"), k("c1", "root"), k("g1", "c1"), k("other")]
    expect([...keySubtreeIds(keys, "root")].sort()).toEqual(["c1", "g1", "root"])
    expect([...keySubtreeIds(keys, "other")]).toEqual(["other"])
  })
})
