import type { UserRole } from "@/types"

const ORDER: UserRole[] = ["user", "model_manager", "system_admin"]

const LABEL: Record<UserRole, string> = {
  user: "Usuario",
  model_manager: "Manager",
  system_admin: "Admin",
}

const HINT: Record<UserRole, string> = {
  user: "Solo usar modelos (chat, audio, imágenes…), sin tocar nada del servidor.",
  model_manager: "Además gestiona modelos, descargas, entrenamientos y dispositivos; sin ajustes del sistema ni usuarios.",
  system_admin: "Todo, incluidos ajustes del servidor y usuarios.",
}

export function maxRoleLabel(value: UserRole | null | undefined): string | null {
  return value ? LABEL[value] : null
}

/** Roles por debajo del dueño: los topes que tiene sentido ofrecer. */
export function lowerRoles(owner: UserRole): UserRole[] {
  return ORDER.slice(0, ORDER.indexOf(owner))
}

/**
 * Tope de permisos de una API key: la clave actúa con el menor entre este y
 * el rol de su dueño. ``null`` = los permisos del dueño. Sin roles por debajo
 * (usuario normal) no se muestra.
 */
export function MaxRolePicker({
  owner,
  value,
  onChange,
  name = "max-role",
}: {
  owner: UserRole
  value: UserRole | null
  onChange: (v: UserRole | null) => void
  name?: string
}) {
  const lower = lowerRoles(owner)
  if (lower.length === 0) return null
  const options: { value: UserRole | null; label: string; hint: string }[] = [
    { value: null, label: `Los mismos que el dueño (${LABEL[owner]})`, hint: HINT[owner] },
    ...[...lower].reverse().map((r) => ({ value: r, label: `Solo ${LABEL[r]}`, hint: HINT[r] })),
  ]
  return (
    <fieldset className="block text-sm" data-testid="max-role-picker">
      <legend className="mb-2 text-muted-foreground">Permisos de la clave</legend>
      <div className="space-y-1.5">
        {options.map((opt) => (
          <label key={opt.value ?? "owner"} className="flex items-start gap-2">
            <input type="radio" name={name} checked={value === opt.value} onChange={() => onChange(opt.value)} className="mt-1 accent-primary" />
            <span>
              {opt.label}
              <span className="block text-xs text-muted-foreground">{opt.hint}</span>
            </span>
          </label>
        ))}
      </div>
      <p className="mt-1.5 text-xs text-muted-foreground">Si la clave se filtra, solo podrá hacer lo que permita este nivel.</p>
    </fieldset>
  )
}

/** Etiqueta para los listados de claves con tope. */
export function MaxRoleBadge({ value }: { value: UserRole | null | undefined }) {
  const label = maxRoleLabel(value)
  if (!label) return null
  return (
    <span className="ml-2 rounded bg-sky-500/15 px-1.5 py-0.5 text-[11px] font-normal text-sky-300" title="La clave tiene menos permisos que su dueño">
      solo {label}
    </span>
  )
}
