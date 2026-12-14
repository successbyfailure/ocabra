import { useEffect, useState } from "react"
import { useSearchParams } from "react-router"
import { api } from "@/api/client"
import { oidcErrorMessage } from "@/pages/Login"
import { useAuthStore } from "@/stores/authStore"
import type { OidcConfig } from "@/types"

/**
 * Vincular la cuenta con el SSO (Keycloak): para quien entró con contraseña y
 * cuya cuenta no se pudo vincular sola (solo se vincula sola si coinciden el
 * usuario y el email verificado). Tras vincularla puede entrar por los dos
 * sitios, y su rol lo decide el SSO en cada inicio de sesión.
 */
export function OidcLinkCard() {
  const user = useAuthStore((s) => s.user)
  const [oidc, setOidc] = useState<OidcConfig | null>(null)
  const [searchParams] = useSearchParams()
  const error = oidcErrorMessage(searchParams.get("oidc_error"))

  useEffect(() => {
    let cancelled = false
    api.auth
      .oidcConfig()
      .then((cfg) => {
        if (!cancelled) setOidc(cfg)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [])

  if (!oidc?.enabled || !user) return null
  if (user.oidcLinked && !error) {
    return (
      <p className="rounded-md border border-border bg-muted/30 px-3 py-2 text-sm text-muted-foreground" data-testid="oidc-linked">
        Tu cuenta está vinculada con el SSO: puedes entrar con «{oidc.label}» y tu rol lo asigna el portal de socios.
      </p>
    )
  }
  const href = `${oidc.loginUrl}?${new URLSearchParams({ link: "true", next: "/api-keys" })}`
  return (
    <div className="rounded-lg border border-border bg-card p-4" data-testid="oidc-link-card">
      <h2 className="text-base font-semibold">Vincular con el SSO</h2>
      <p className="mt-1 text-sm text-muted-foreground">
        Vincula esta cuenta con tu identidad del portal de socios para entrar con «{oidc.label}». Conservas
        contraseña, claves y grupos; a partir de entonces tu rol lo asigna el portal en cada inicio de sesión.
      </p>
      {error && (
        <div role="alert" className="mt-2 rounded-md border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {error}
        </div>
      )}
      <a
        href={href}
        className="mt-3 inline-block rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90"
      >
        Vincular cuenta
      </a>
    </div>
  )
}
