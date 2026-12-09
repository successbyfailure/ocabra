import { useCallback, useEffect, useMemo, useState } from "react"
import { Loader2, Plus, Trash2, Upload, Users } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"
import type { WakewordDevice, WakewordSampleFile, WakewordSampleKind, WakewordSampleSet } from "@/types/wakeword"
import { ConfirmAction } from "../common/ConfirmAction"
import { GuidedRecorder } from "./GuidedRecorder"
import { NearMissPhrases } from "./NearMissPhrases"
import { nearMissScript, positiveScript } from "./recordingQuality"
import { DeviceRecorder } from "./devices/DeviceRecorder"
import { MicSourcePicker } from "./devices/MicSourcePicker"
import { InlineName } from "./InlineName"
import { SampleRecorder } from "./SampleRecorder"

const ACCEPT = ".wav,.mp3,.ogg,.webm,.zip,audio/*,application/zip"
const input = "rounded-md border border-border bg-background px-2 py-1.5 text-sm"

/** Tomas por persona (las que no llevan nombre van a «sin nombre»). */
export function speakerCounts(files: WakewordSampleFile[]): [string, number][] {
  const counts = new Map<string, number>()
  for (const f of files) {
    const key = f.speaker || "sin nombre"
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1])
}

/**
 * Un conjunto abierto: quién graba, grabación (guiada para positivos, larga
 * para el audio de la casa), subida de ficheros, recuento por persona y tomas
 * con escucha y borrado. Lo usan el asistente y «Mejora el modelo con tu voz».
 */
export function SampleSetEditor({
  set,
  kind,
  onChanged,
  idPrefix = kind,
  reloadToken = 0,
}: {
  set: WakewordSampleSet
  kind: WakewordSampleKind
  onChanged: () => void
  idPrefix?: string
  /** Cambia cuando se añaden tomas desde fuera (p. ej. «Probar con tu voz»): vuelve a listar. */
  reloadToken?: number
}) {
  const [speaker, setSpeaker] = useState("")
  const [files, setFiles] = useState<WakewordSampleFile[]>([])
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [device, setDevice] = useState<WakewordDevice | null>(null)
  const [nearPhrases, setNearPhrases] = useState<string[]>([])

  const loadFiles = useCallback(async () => {
    try {
      setFiles(await api.training.wakeword.sampleSets.files(set.id))
    } catch {
      setFiles([])
    }
  }, [set.id])

  useEffect(() => {
    void loadFiles()
  }, [loadFiles, reloadToken])

  const upload = async (blobs: (File | Blob)[], filename?: string) => {
    if (!blobs.length) return
    setUploading(true)
    try {
      const result = await api.training.wakeword.sampleSets.upload(set.id, blobs, speaker.trim() || null, filename)
      if (result.rejected.length) {
        const first = result.rejected[0]
        toast.warning(`${result.rejected.length} fichero(s) rechazado(s): ${first.name}: ${first.reason}`)
      } else if (blobs.length > 1 || blobs[0] instanceof File) {
        toast.success(`${result.added.length} muestra(s) añadida(s)`)
      }
      await loadFiles()
      onChanged()
    } finally {
      setUploading(false)
    }
  }

  const removeFile = async (name: string) => {
    try {
      await api.training.wakeword.sampleSets.removeFile(set.id, name)
      await loadFiles()
      onChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo borrar la toma")
    }
  }

  const counts = useMemo(() => speakerCounts(files), [files])
  const speakerTakes = files.filter((f) => (f.speaker || "") === speaker.trim()).length

  return (
    <div className="space-y-3 rounded-lg border border-border p-3">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor={`spk-${idPrefix}-${set.id}`}>{kind === "ambient" ? "Dónde o quién (opcional)" : "Quién graba"}</label>
          <input id={`spk-${idPrefix}-${set.id}`} className={input} value={speaker} onChange={(e) => setSpeaker(e.target.value)} placeholder="Nombre (opcional)" />
        </div>
        {kind !== "ambient" && (
          <p className="text-xs text-muted-foreground">
            {speaker.trim() ? `${speaker.trim()}: ${speakerTakes} tomas` : `${files.length} tomas en «${set.name}»`}
          </p>
        )}
      </div>

      <MicSourcePicker value={device} onChange={setDevice} />

      {kind === "positive" ? (
        <GuidedRecorder
          speaker={speaker}
          files={files}
          disabled={uploading}
          device={device}
          script={positiveScript(set.phrase ?? "")}
          upload={(blob, filename) => upload([blob], filename)}
        />
      ) : kind === "near_miss" ? (
        <>
          <NearMissPhrases setId={set.id} word={set.phrase ?? ""} language={set.language ?? "es"} onChange={setNearPhrases} />
          <GuidedRecorder
            speaker={speaker}
            files={files}
            disabled={uploading}
            device={device}
            script={nearMissScript(nearPhrases)}
            upload={(blob, filename) => upload([blob], filename)}
          />
        </>
      ) : device ? (
        <DeviceRecorder key={device.id} device={device} mode="long" disabled={uploading} onRecorded={(blob, filename) => upload([blob], filename)} />
      ) : (
        <SampleRecorder mode="long" disabled={uploading} onRecorded={(blob, filename) => upload([blob], filename)} />
      )}

      <label
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void upload([...e.dataTransfer.files]).catch((err: unknown) => toast.error(err instanceof Error ? err.message : "No se pudo subir"))
        }}
        className={`flex cursor-pointer flex-col items-center gap-1 rounded-md border border-dashed px-3 py-4 text-xs text-muted-foreground ${dragging ? "border-primary bg-primary/5" : "border-border"}`}
      >
        {uploading ? <Loader2 size={16} className="animate-spin" /> : <Upload size={16} />}
        Arrastra aquí WAV, MP3, OGG o un ZIP, o pulsa para elegir
        <input
          type="file"
          multiple
          accept={ACCEPT}
          className="hidden"
          onChange={(e) => {
            const list = [...(e.target.files ?? [])]
            e.target.value = ""
            void upload(list).catch((err: unknown) => toast.error(err instanceof Error ? err.message : "No se pudo subir"))
          }}
        />
      </label>

      {counts.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <Users size={12} className="text-muted-foreground" />
          {counts.map(([name, n]) => (
            <span key={name} className="rounded bg-muted px-1.5 py-0.5">
              {name}: {n}
            </span>
          ))}
        </div>
      )}

      {files.length > 0 && (
        <div className="max-h-64 space-y-1 overflow-y-auto">
          {[...files].reverse().map((f) => (
            <div key={f.name} className="flex items-center gap-2 text-xs">
              <audio controls preload="none" src={api.training.wakeword.sampleSets.fileUrl(set.id, f.name)} className="h-7 max-w-[220px]" />
              <span className="flex-1 truncate font-mono text-muted-foreground">{f.name}</span>
              {f.speaker && <span className="text-muted-foreground">{f.speaker}</span>}
              {f.seconds != null && <span className="text-muted-foreground">{f.seconds.toFixed(1)} s</span>}
              <ConfirmAction
                ariaLabel={`Borrar ${f.name}`}
                title="Borrar la toma"
                description={`Se borra «${f.name}» del servidor. No se puede deshacer.`}
                confirmLabel="Borrar"
                onConfirm={() => removeFile(f.name)}
                className="rounded p-1 text-muted-foreground hover:bg-muted"
              >
                <Trash2 size={12} />
              </ConfirmAction>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

/**
 * Conjuntos de muestras del usuario de un tipo (positivos o audio de la casa):
 * elegir cuáles entran en el trabajo, crear uno, grabar, subir y borrar tomas.
 */
export function SampleSetPanel({
  kind,
  language,
  phrase,
  sets,
  selected,
  onSelectedChange,
  onSetsChanged,
  selectable = true,
}: {
  kind: WakewordSampleKind
  language: string
  phrase: string
  sets: WakewordSampleSet[]
  selected: string[]
  onSelectedChange: (ids: string[]) => void
  onSetsChanged: () => void
  /** Casillas «usar en este entrenamiento» (el asistente); sin ellas, solo gestionar. */
  selectable?: boolean
}) {
  const mine = sets.filter((s) => s.kind === kind)
  const [openId, setOpenId] = useState<string | null>(null)
  const [newName, setNewName] = useState("")
  const [confirmDelete, setConfirmDelete] = useState<WakewordSampleSet | null>(null)

  const open = mine.find((s) => s.id === openId) ?? null

  const toggle = (id: string) =>
    onSelectedChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id])

  const create = async () => {
    const name =
      newName.trim() ||
      (kind === "positive" ? `${phrase || "palabra"} · grabaciones` : kind === "near_miss" ? `${phrase || "palabra"} · frases parecidas` : "audio de la casa")
    try {
      const set = await api.training.wakeword.sampleSets.create({ name, kind, language, phrase: kind === "ambient" ? null : phrase })
      setNewName("")
      setOpenId(set.id)
      if (!selected.includes(set.id)) onSelectedChange([...selected, set.id])
      onSetsChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el conjunto")
    }
  }

  const rename = async (set: WakewordSampleSet, name: string) => {
    await api.training.wakeword.sampleSets.rename(set.id, name)
    onSetsChanged()
  }

  const removeSet = async (set: WakewordSampleSet) => {
    try {
      await api.training.wakeword.sampleSets.remove(set.id)
      onSelectedChange(selected.filter((x) => x !== set.id))
      if (openId === set.id) setOpenId(null)
      onSetsChanged()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo borrar el conjunto")
    }
  }

  return (
    <div className="space-y-3">
      <div className="space-y-1.5">
        {mine.length === 0 && <p className="text-xs text-muted-foreground">Aún no hay conjuntos de este tipo.</p>}
        {mine.map((s) => (
          <div
            key={s.id}
            className={`flex flex-wrap items-center gap-2 rounded-md border px-2 py-1.5 text-sm ${openId === s.id ? "border-primary bg-primary/5" : "border-border"}`}
          >
            {selectable && <input type="checkbox" checked={selected.includes(s.id)} onChange={() => toggle(s.id)} aria-label={`Usar ${s.name}`} />}
            <InlineName value={s.name} ariaLabel={`Cambiar el nombre de ${s.name}`} onSave={(name) => rename(s, name)} className="flex-1">
              <button type="button" className="min-w-0 truncate text-left hover:underline" onClick={() => setOpenId(openId === s.id ? null : s.id)}>
                {s.name}
              </button>
            </InlineName>
            <span className="text-xs text-muted-foreground">
              {s.sampleCount} {kind === "positive" ? "tomas" : kind === "near_miss" ? "frases" : "clips"} · {Math.round(s.totalSeconds / 60)} min
              {s.speakers.length ? ` · ${s.speakers.length} persona${s.speakers.length === 1 ? "" : "s"}` : ""}
              {s.phrase && kind === "positive" && s.phrase !== phrase ? ` · «${s.phrase}»` : ""}
            </span>
            <button type="button" onClick={() => setConfirmDelete(s)} className="rounded p-1 text-muted-foreground hover:bg-muted" aria-label={`Borrar ${s.name}`}>
              <Trash2 size={12} />
            </button>
          </div>
        ))}
        <div className="flex gap-2">
          <input
            className={`${input} flex-1`}
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder={kind === "positive" ? "Nombre del conjunto (p. ej. familia)" : "Nombre (p. ej. salón por la tarde)"}
          />
          <button type="button" onClick={() => void create()} className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 text-xs hover:bg-muted">
            <Plus size={12} /> Crear conjunto
          </button>
        </div>
      </div>

      {open && <SampleSetEditor key={open.id} set={open} kind={kind} onChanged={onSetsChanged} />}

      <ConfirmDialog
        open={confirmDelete !== null}
        onOpenChange={(o) => !o && setConfirmDelete(null)}
        title="Borrar el conjunto"
        description={`Se borran «${confirmDelete?.name ?? ""}» y todas sus grabaciones del servidor. Los modelos ya entrenados con ellas no cambian.`}
        variant="danger"
        confirmLabel="Borrar"
        onConfirm={() => confirmDelete && void removeSet(confirmDelete)}
      />
    </div>
  )
}
