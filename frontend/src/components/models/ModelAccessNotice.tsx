import { useCallback, useEffect, useState } from "react"
import { Link } from "react-router"
import { ShieldAlert, ShieldCheck } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { SectionCard } from "@/components/common/SectionCard"
import { useIsAdmin } from "@/hooks/useAuth"
import type { Group } from "@/types"

/**
 * Grupos que ven un modelo. Un grupo lo ve si da acceso a todos los modelos o
 * si tiene concedido alguno de sus nombres: la clave pública (`gemma4:26b`),
 * que el servidor amplía a todos sus despliegues y perfiles, o un id concreto
 * (`llama_cpp/gemma4:26b`, un perfil). Mismo criterio que
 * `_expand_model_grants` en el backend.
 */
export function groupsThatSee(
  groups: Group[],
  membership: Record<string, Set<string>>,
  ids: string[],
): Group[] {
  const names = ids.filter(Boolean)
  return groups.filter(
    (g) => g.grantsAllModels || names.some((id) => membership[g.id]?.has(id)),
  )
}

interface ModelAccessNoticeProps {
  /** Nombre público del modelo: lo que se concede al añadirlo a un grupo. */
  modelKey: string
  /** Otros nombres del mismo modelo (id de despliegue, perfiles). */
  aliases?: string[]
}

/**
 * Aviso tras el alta: un modelo nuevo no lo ve ninguna clave de rol `user`
 * hasta que está en uno de sus grupos. Dice qué grupos lo ven, o que solo los
 * administradores, y deja añadirlo a un grupo con un clic. Nunca concede
 * nada por su cuenta. Quien no gestiona grupos (los endpoints de grupos son de
 * system_admin) ve el aviso sin el botón.
 */
export function ModelAccessNotice({ modelKey, aliases = [] }: ModelAccessNoticeProps) {
  const isAdmin = useIsAdmin()
  const [groups, setGroups] = useState<Group[] | null>(null)
  const [membership, setMembership] = useState<Record<string, Set<string>>>({})
  const [failed, setFailed] = useState(false)
  const [target, setTarget] = useState("")
  const [adding, setAdding] = useState(false)

  const aliasKey = aliases.join("\u0000")
  const load = useCallback(async () => {
    if (!isAdmin) return
    try {
      const gs = await api.groups.list()
      const lists = await Promise.all(gs.map((g) => api.groups.listModels(g.id).catch(() => [] as string[])))
      setMembership(Object.fromEntries(gs.map((g, i) => [g.id, new Set(lists[i])])))
      setGroups(gs)
      const preferred = gs.find((g) => g.isDefault && !g.grantsAllModels) ?? gs.find((g) => !g.grantsAllModels)
      setTarget(preferred?.id ?? "")
    } catch {
      setFailed(true)
    }
  }, [isAdmin])

  useEffect(() => {
    void load()
  }, [load, modelKey, aliasKey])

  const groupsLink = (
    <Link to="/groups" className="underline">
      Grupos
    </Link>
  )

  if (!isAdmin || failed) {
    return (
      <SectionCard
        icon={ShieldAlert}
        tone="amber"
        testId="model-access-notice"
        title="Solo lo ven los administradores"
        description={
          <>
            Un modelo recién dado de alta no sale en /v1/models para las claves de rol user hasta que un
            administrador lo añade a uno de sus grupos.
          </>
        }
      />
    )
  }

  if (groups === null) {
    return (
      <SectionCard
        icon={ShieldCheck}
        tone="sky"
        testId="model-access-notice"
        title="Quién puede usarlo"
        description="Comprobando qué grupos lo ven…"
      />
    )
  }

  const seen = groupsThatSee(groups, membership, [modelKey, ...aliases])
  if (seen.length > 0) {
    return (
      <SectionCard
        icon={ShieldCheck}
        tone="emerald"
        testId="model-access-notice"
        title="Quién puede usarlo"
        description={
          <>
            Lo ven los administradores y las claves {seen.length === 1 ? "del grupo " : "de los grupos "}
            {seen.map((g, i) => (
              <span key={g.id}>
                {i > 0 && ", "}
                <strong>{g.name}</strong>
              </span>
            ))}
            .
          </>
        }
      />
    )
  }

  const addable = groups.filter((g) => !g.grantsAllModels)
  const add = async () => {
    const group = addable.find((g) => g.id === target)
    if (!group) return
    setAdding(true)
    try {
      await api.groups.addModel(group.id, modelKey)
      setMembership((m) => ({ ...m, [group.id]: new Set([...(m[group.id] ?? []), modelKey]) }))
      toast.success(`${modelKey} añadido al grupo ${group.name}`)
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
    } finally {
      setAdding(false)
    }
  }

  return (
    <SectionCard
      icon={ShieldAlert}
      tone="amber"
      testId="model-access-notice"
      title="Solo lo ven los administradores"
      description={
        addable.length > 0 ? (
          <>
            Las claves de rol user no lo verán en /v1/models hasta que esté en uno de sus grupos. Añádelo aquí o
            en {groupsLink}.
          </>
        ) : (
          <>No hay grupos a los que añadirlo: créalos en {groupsLink}.</>
        )
      }
    >
      {addable.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          {addable.length > 1 && (
            <select
              aria-label="Grupo"
              value={target}
              onChange={(event) => setTarget(event.target.value)}
              className="rounded-md border border-border bg-background px-2 py-1 text-sm"
            >
              {addable.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.name}
                  {g.isDefault ? " (por defecto)" : ""}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            onClick={() => void add()}
            disabled={adding || !target}
            className="rounded-md border border-primary/40 bg-primary/10 px-3 py-1 text-sm hover:bg-primary/20 disabled:opacity-50"
          >
            {adding
              ? "Añadiendo…"
              : `Añadir al grupo ${addable.find((g) => g.id === target)?.name ?? ""}`}
          </button>
        </div>
      )}
    </SectionCard>
  )
}
