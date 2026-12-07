// Borradores en sessionStorage: sobreviven a cambiar de pestaña o recargar,
// no a cerrar el navegador (no son datos del servidor).

export function loadDraft<T>(key: string): T | null {
  try {
    const raw = window.sessionStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : null
  } catch {
    return null
  }
}

export function saveDraft(key: string, value: unknown): void {
  try {
    window.sessionStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Sin espacio o sin sessionStorage: el borrador solo vive en memoria.
  }
}

export function clearDraft(key: string): void {
  try {
    window.sessionStorage.removeItem(key)
  } catch {
    // nada
  }
}
