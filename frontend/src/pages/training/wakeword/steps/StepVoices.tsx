import { LicenseBadge, languageLabel } from "../wakewordFormat"
import { PreviewStrip } from "../PreviewStrip"
import { estimateSamples } from "../wakewordLogic"
import { NumberField, PercentField, Toggle, labelCls as label } from "../../common/fields"
import { card, type StepProps } from "../wizardShared"

export function StepVoices({ state, setSources, resources, userSamples }: StepProps & { userSamples: number }) {
  const cfg = state.config
  const previewBase = { phrase: state.wakeWord.trim(), language: state.language }
  const estimate = estimateSamples(cfg, resources, userSamples)
  return (
      <div className="space-y-3">
        <div className={card}>
          <Toggle checked={cfg.sources.piper.enabled} onChange={(enabled) => setSources({ piper: { ...cfg.sources.piper, enabled } })}>
            <span className="font-medium">Voces Piper ({languageLabel(state.language)})</span>
            <span className="block text-xs text-muted-foreground">
              Voces de síntesis del idioma; las que suenan mal ya están fuera. «Escuchar» usa las voces Piper instaladas en
              oCabra, que pueden no ser las mismas.
            </span>
          </Toggle>
          {cfg.sources.piper.enabled && (
            <>
              <div className="flex flex-wrap items-end gap-3">
                <NumberField className="w-36" label="Muestras" min={0} step={500} value={cfg.sources.piper.count}
                  onChange={(v) => setSources({ piper: { ...cfg.sources.piper, count: v ?? 0 } })} />
                <PreviewStrip label="Generar y escuchar 6" disabled={!state.wakeWord.trim()}
                  requests={() => [{ ...previewBase, source: "piper", count: 6 }]} />
              </div>
              <div className="grid max-h-48 gap-1 overflow-y-auto sm:grid-cols-2 lg:grid-cols-3">
                {(resources?.piperVoices ?? []).map((v) => {
                  const all = cfg.sources.piper.voices === "all"
                  const checked = all || (cfg.sources.piper.voices as string[]).includes(v.id)
                  return (
                    <label key={v.id} className="flex items-center gap-2 text-xs">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => {
                          const current = all ? (resources?.piperVoices ?? []).map((x) => x.id) : (cfg.sources.piper.voices as string[])
                          const next = checked ? current.filter((id) => id !== v.id) : [...current, v.id]
                          const voices = next.length === (resources?.piperVoices.length ?? -1) ? "all" : next
                          setSources({ piper: { ...cfg.sources.piper, voices } })
                        }}
                      />
                      <span className="truncate">{v.name}</span>
                      {v.quality && <span className="text-muted-foreground">{v.quality}</span>}
                      {v.speakers && v.speakers > 1 && <span className="text-muted-foreground">{v.speakers} voces</span>}
                    </label>
                  )
                })}
                {resources && !resources.piperVoices.length && <p className="text-xs text-muted-foreground">No hay voces Piper para este idioma.</p>}
              </div>
            </>
          )}
        </div>

        <div className={card}>
          <Toggle
            checked={cfg.sources.libritts.enabled}
            onChange={(enabled) => setSources({ libritts: { ...cfg.sources.libritts, enabled } })}
          >
            <span className="font-medium">LibriTTS (cientos de voces)</span>
            <span className="block text-xs text-muted-foreground">
              Inglés con fonemas adaptados: aporta variedad de timbres aunque el acento no sea el tuyo. No se puede escuchar
              antes: se genera dentro del entrenador.
              {resources && !resources.libritts.available ? " No disponible en este nodo." : ""}
              {resources?.libritts.note ? ` ${resources.libritts.note}` : ""}
            </span>
          </Toggle>
          {cfg.sources.libritts.enabled && (
            <NumberField className="w-36" label="Muestras" min={0} step={500} value={cfg.sources.libritts.count}
              onChange={(v) => setSources({ libritts: { ...cfg.sources.libritts, count: v ?? 0 } })} />
          )}
        </div>

        <div className={card}>
          <Toggle checked={cfg.sources.clones.enabled} onChange={(enabled) => setSources({ clones: { ...cfg.sources.clones, enabled } })}>
            <span className="font-medium">Locutores clonados</span>
            <span className="block text-xs text-muted-foreground">
              Voces reales de corpus abiertos clonadas con los modelos TTS de oCabra: lo que más mejora el acierto con gente
              que el modelo no ha oído.
            </span>
          </Toggle>
          {cfg.sources.clones.enabled && (
            <div className="grid gap-3 lg:grid-cols-2">
              <div>
                <p className={label}>Motores (modelos TTS instalados)</p>
                {(resources?.cloneEngines ?? []).map((e) => (
                  <div key={e.modelId} className="flex flex-wrap items-center gap-2 py-0.5">
                    <label className="flex items-center gap-2 text-xs">
                      <input
                        type="checkbox"
                        checked={cfg.sources.clones.engines.includes(e.modelId)}
                        onChange={(ev) =>
                          setSources({
                            clones: {
                              ...cfg.sources.clones,
                              engines: ev.target.checked ? [...cfg.sources.clones.engines, e.modelId] : cfg.sources.clones.engines.filter((x) => x !== e.modelId),
                            },
                          })
                        }
                      />
                      {e.name}
                    </label>
                    <PreviewStrip label="Generar y escuchar 6" disabled={!state.wakeWord.trim()}
                      requests={() => [{ ...previewBase, source: "clone", engine: e.modelId, corpus: cfg.sources.clones.corpora[0], count: 6 }]} />
                  </div>
                ))}
                {resources && !resources.cloneEngines.length && (
                  <p className="text-xs text-amber-300">No hay modelos de clonación instalados (Qwen3-TTS Base o Chatterbox multilingüe).</p>
                )}
              </div>
              <div>
                <p className={label}>Corpus de locutores</p>
                {(resources?.corpora ?? []).map((c) => (
                  <label key={c.id} className="flex flex-wrap items-center gap-2 py-0.5 text-xs">
                    <input
                      type="checkbox"
                      checked={cfg.sources.clones.corpora.includes(c.id)}
                      onChange={(ev) =>
                        setSources({
                          clones: {
                            ...cfg.sources.clones,
                            corpora: ev.target.checked ? [...cfg.sources.clones.corpora, c.id] : cfg.sources.clones.corpora.filter((x) => x !== c.id),
                          },
                        })
                      }
                    />
                    <span>{c.name}</span>
                    {c.accent && <span className="rounded bg-muted px-1.5 py-0.5">{c.accent}</span>}
                    {c.speakers != null && <span className="text-muted-foreground">{c.speakers} locutores</span>}
                    <LicenseBadge license={c.license} />
                  </label>
                ))}
              </div>
              <div className="flex flex-wrap gap-3 lg:col-span-2">
                <NumberField className="w-40" label="Muestras por locutor" min={1} value={cfg.sources.clones.per_speaker}
                  onChange={(v) => setSources({ clones: { ...cfg.sources.clones, per_speaker: v ?? 1 } })} />
                <PercentField
                  className="w-56"
                  label="Locutores reservados para la prueba"
                  max={50}
                  value={cfg.sources.clones.holdout_share}
                  onChange={(holdout_share) => setSources({ clones: { ...cfg.sources.clones, holdout_share } })}
                  hint="Estos locutores no se usan al entrenar: sirven para medir el acierto con voces que el modelo no ha oído."
                />
              </div>
            </div>
          )}
        </div>

        <p className="text-sm" data-testid="ww-estimate">
          Muestras estimadas: <strong>{estimate.total.toLocaleString()}</strong>
          <span className="text-muted-foreground">
            {" "}(Piper {estimate.piper.toLocaleString()} · LibriTTS {estimate.libritts.toLocaleString()} · clones{" "}
            {estimate.clones.toLocaleString()} · tuyas {estimate.user.toLocaleString()})
            {cfg.stt_filter ? "; el filtro de inteligibilidad (reconocedor de voz) descartará las que no se entienden (~25 % de Piper/LibriTTS)" : ""}
          </span>
        </p>
      </div>
  )
}
