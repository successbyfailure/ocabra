import { useEffect, useRef } from "react"
import { toast } from "sonner"
import { ImageDropTile } from "@/components/playground/ImageInterface"

export interface PickedImage {
  file: File
  url: string
}

/** Una imagen de entrada: clic, arrastrar o Ctrl+V (si la pestaña se ve). */
export function PickImage({
  label,
  value,
  onChange,
  hint,
  active = true,
}: {
  label: string
  value: PickedImage | null
  onChange: (next: PickedImage | null) => void
  hint?: string
  /** Solo la pestaña visible escucha Ctrl+V. */
  active?: boolean
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const take = (file: File | null | undefined) => {
    if (!file) return
    if (!file.type.startsWith("image/")) return toast.error("Eso no es una imagen")
    onChange({ file, url: URL.createObjectURL(file) })
  }
  useEffect(() => {
    if (!active) return
    const onPaste = (e: ClipboardEvent) => {
      const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith("image/"))
      if (item) take(item.getAsFile())
    }
    window.addEventListener("paste", onPaste)
    return () => window.removeEventListener("paste", onPaste)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active])
  const paste = async () => {
    try {
      for (const item of await navigator.clipboard.read()) {
        const type = item.types.find((t) => t.startsWith("image/"))
        if (type) return take(new File([await item.getType(type)], "pegada.png", { type }))
      }
      toast.error("No hay ninguna imagen en el portapapeles")
    } catch {
      toast.error("El navegador no deja leer el portapapeles: usa Ctrl+V")
    }
  }
  return (
    <>
      <ImageDropTile
        label={label}
        previewUrl={value?.url ?? null}
        onPick={() => inputRef.current?.click()}
        onClear={() => onChange(null)}
        onPaste={() => void paste()}
        onDropFile={take}
        hint={hint}
      />
      <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={(e) => take(e.target.files?.[0])} />
    </>
  )
}

/** Mensaje de error de una respuesta de oCabra (formatos OpenAI y FastAPI). */
export async function errorOf(response: Response): Promise<string> {
  const body = await response.json().catch(() => ({}))
  const detail = body?.error?.message ?? body?.detail?.error?.message ?? body?.detail ?? `HTTP ${response.status}`
  return typeof detail === "string" ? detail : JSON.stringify(detail)
}

/** Descarga un blob con un nombre. */
export function download(url: string, name: string) {
  const a = document.createElement("a")
  a.href = url
  a.download = name
  a.click()
}
