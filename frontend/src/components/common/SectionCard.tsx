import type { LucideIcon } from "lucide-react"

/**
 * Bloque de contenido con cabecera visible: icono en un recuadro de color,
 * título de tamaño de sección, una línea de explicación y acciones a la
 * derecha. Separa claramente un bloque del siguiente (borde, fondo y aire),
 * para que una pantalla con varias cosas se lea de un vistazo.
 */
export function SectionCard({
  icon: Icon,
  title,
  description,
  actions,
  tone = "primary",
  children,
  testId,
}: {
  icon: LucideIcon
  title: React.ReactNode
  description?: React.ReactNode
  actions?: React.ReactNode
  /** Color del recuadro del icono. */
  tone?: "primary" | "emerald" | "amber" | "sky" | "rose" | "violet"
  children?: React.ReactNode
  testId?: string
}) {
  const tones: Record<string, string> = {
    primary: "bg-primary/15 text-primary",
    emerald: "bg-emerald-500/15 text-emerald-300",
    amber: "bg-amber-500/15 text-amber-300",
    sky: "bg-sky-500/15 text-sky-300",
    rose: "bg-rose-500/15 text-rose-300",
    violet: "bg-violet-500/15 text-violet-300",
  }
  return (
    <section className="rounded-xl border border-border bg-card shadow-sm" data-testid={testId}>
      <header className="flex flex-wrap items-start gap-3 border-b border-border px-4 py-3">
        <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${tones[tone]}`}>
          <Icon size={18} />
        </span>
        <div className="min-w-0 flex-1">
          <h2 className="text-base font-semibold leading-tight">{title}</h2>
          {description && <p className="mt-0.5 text-sm text-muted-foreground">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
      {children && <div className="space-y-3 p-4">{children}</div>}
    </section>
  )
}

/** Chip de estado con punto de color. */
export function StatusChip({ tone, children }: { tone: "ok" | "warn" | "bad" | "idle"; children: React.ReactNode }) {
  const tones = {
    ok: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
    warn: "border-amber-500/40 bg-amber-500/10 text-amber-300",
    bad: "border-red-500/40 bg-red-500/10 text-red-300",
    idle: "border-border bg-muted/40 text-muted-foreground",
  }
  const dots = { ok: "bg-emerald-400", warn: "bg-amber-400", bad: "bg-red-400", idle: "bg-muted-foreground" }
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium ${tones[tone]}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dots[tone]}`} />
      {children}
    </span>
  )
}
