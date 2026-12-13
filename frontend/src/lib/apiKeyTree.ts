// Jerarquía de API keys: una clave creada con otra cuelga de ella
// (parentKeyId). Para pintarlas agrupadas, cada madre va seguida de su
// descendencia, con la profundidad para sangrar.

export interface KeyTreeRow<K> {
  key: K
  depth: number
  /** Cuántas descendientes tiene (a cualquier profundidad). */
  descendants: number
}

/**
 * Ordena las claves como árbol conservando el orden recibido entre hermanas.
 * Una clave cuya madre no está en la lista (otro dueño, purgada…) se trata
 * como raíz, así nunca desaparece nada de la tabla.
 */
export function orderKeysAsTree<K extends { id: string; parentKeyId?: string | null }>(
  keys: K[],
): KeyTreeRow<K>[] {
  const ids = new Set(keys.map((k) => k.id))
  const children = new Map<string, K[]>()
  const roots: K[] = []
  for (const k of keys) {
    const parent = k.parentKeyId
    if (parent && parent !== k.id && ids.has(parent)) {
      const list = children.get(parent) ?? []
      list.push(k)
      children.set(parent, list)
    } else {
      roots.push(k)
    }
  }
  const out: KeyTreeRow<K>[] = []
  const seen = new Set<string>()
  const visit = (k: K, depth: number): number => {
    if (seen.has(k.id)) return 0
    seen.add(k.id)
    const row: KeyTreeRow<K> = { key: k, depth, descendants: 0 }
    out.push(row)
    for (const child of children.get(k.id) ?? []) {
      row.descendants += 1 + visit(child, depth + 1)
    }
    return row.descendants
  }
  roots.forEach((k) => visit(k, 0))
  // Ciclos imposibles en la BD, pero por si acaso: nada se queda fuera.
  keys.forEach((k) => visit(k, 0))
  return out
}

/** Ids de una clave y toda su descendencia (para marcar la cascada al revocar). */
export function keySubtreeIds<K extends { id: string; parentKeyId?: string | null }>(
  keys: K[],
  rootId: string,
): Set<string> {
  const out = new Set([rootId])
  let grew = true
  while (grew) {
    grew = false
    for (const k of keys) {
      if (k.parentKeyId && out.has(k.parentKeyId) && !out.has(k.id)) {
        out.add(k.id)
        grew = true
      }
    }
  }
  return out
}
