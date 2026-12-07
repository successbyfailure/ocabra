import { useState, type ReactNode } from "react"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"

/**
 * Botón que pide confirmación antes de hacer algo destructivo o que cuesta
 * dinero (borrar, cancelar, reanudar en un pod, reconstruir…).
 */
export function ConfirmAction({
  children,
  title,
  description,
  confirmLabel,
  onConfirm,
  variant = "danger",
  className,
  disabled,
  ariaLabel,
}: {
  children: ReactNode
  title: string
  description: string
  confirmLabel: string
  onConfirm: () => void | Promise<void>
  variant?: "danger" | "default"
  className?: string
  disabled?: boolean
  ariaLabel?: string
}) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        onClick={() => setOpen(true)}
        className={className ?? "inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted disabled:opacity-50"}
      >
        {children}
      </button>
      <ConfirmDialog
        open={open}
        onOpenChange={setOpen}
        title={title}
        description={description}
        confirmLabel={confirmLabel}
        variant={variant}
        onConfirm={() => void onConfirm()}
      />
    </>
  )
}
