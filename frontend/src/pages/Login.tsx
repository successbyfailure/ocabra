import { useEffect, useState, type FormEvent } from "react"
import { Navigate, useNavigate, useSearchParams } from "react-router"
import { api } from "@/api/client"
import { useAuthStore } from "@/stores/authStore"
import type { OidcConfig } from "@/types"

/** Qué decir cuando el login con OIDC vuelve con ?oidc_error=<código>. */
const OIDC_ERRORS: Record<string, string> = {
  provider_error: "El proveedor de identidad canceló o rechazó el inicio de sesión.",
  state_mismatch: "El inicio de sesión caducó o se abrió en otra pestaña. Vuelve a intentarlo.",
  token_exchange_failed: "El proveedor de identidad no aceptó el código de inicio de sesión.",
  invalid_token: "La respuesta del proveedor de identidad no es válida.",
  account_conflict: "Esa identidad o tu cuenta ya están vinculadas a otra. Avisa a un administrador.",
  not_a_member: "Tu cuenta no es de socio activo: oCabra solo está disponible para socios.",
  member_suspended: "Tu cuenta de socio está suspendida.",
  link_required:
    "Ya hay una cuenta de oCabra que parece tuya. Entra con tu usuario y contraseña y vincúlala desde «API Keys» → «Vincular con Makespace».",
  session_required: "Para vincular tu cuenta, primero entra con tu usuario y contraseña.",
  account_disabled: "Tu cuenta de oCabra está desactivada.",
  not_registered: "No tienes cuenta en oCabra. Pide a un administrador que te la cree.",
  provider_unreachable: "No se puede contactar con el proveedor de identidad.",
  provider_misconfigured: "El proveedor de identidad está mal configurado en oCabra.",
}

export function oidcErrorMessage(code: string | null): string | null {
  if (!code) return null
  return OIDC_ERRORS[code] ?? `No se pudo iniciar sesión con el proveedor (${code}).`
}

export function Login() {
  const user = useAuthStore((s) => s.user)
  const isLoading = useAuthStore((s) => s.isLoading)
  const setUser = useAuthStore((s) => s.setUser)

  const navigate = useNavigate()

  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [remember, setRemember] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [searchParams] = useSearchParams()
  const oidcError = oidcErrorMessage(searchParams.get("oidc_error"))
  const [oidc, setOidc] = useState<OidcConfig | null>(null)

  useEffect(() => {
    let cancelled = false
    api.auth
      .oidcConfig()
      .then((cfg) => {
        if (!cancelled) setOidc(cfg)
      })
      .catch(() => {
        // Servidor sin OIDC (o antiguo): solo el formulario.
      })
    return () => {
      cancelled = true
    }
  }, [])

  // While auth is being bootstrapped, show a spinner
  if (isLoading) {
    return (
      <div className="flex h-screen items-center justify-center bg-background">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent" />
      </div>
    )
  }

  // Already authenticated → go to dashboard
  if (user) {
    return <Navigate to="/dashboard" replace />
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    setError(null)
    setSubmitting(true)
    try {
      const { user: loggedIn } = await api.auth.login(username, password, remember)
      setUser(loggedIn)
      navigate("/dashboard", { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : "Credenciales incorrectas")
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4">
      <div className="w-full max-w-sm rounded-xl border border-border bg-card p-8 shadow-lg transition-all duration-200">
        {/* Logo / Title */}
        <div className="mb-6 text-center">
          <img src="/ocabra-borg.png" alt="" width={64} height={64} className="mx-auto mb-3" />
          <span className="text-2xl font-bold tracking-tight text-foreground">oCabra</span>
          <p className="mt-1 text-sm text-muted-foreground">AI Server — Inicia sesion para continuar</p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {/* Username or email */}
          <div className="space-y-1">
            <label htmlFor="username" className="text-sm font-medium text-foreground">
              Usuario o email
            </label>
            <input
              id="username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/50"
              placeholder="tu-usuario o tu@email.com"
            />
          </div>

          {/* Password */}
          <div className="space-y-1">
            <label htmlFor="password" className="text-sm font-medium text-foreground">
              Contraseña
            </label>
            <input
              id="password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/50"
              placeholder="••••••••"
            />
          </div>

          {/* Remember me */}
          <div className="flex items-center gap-2">
            <input
              id="remember"
              type="checkbox"
              checked={remember}
              onChange={(e) => setRemember(e.target.checked)}
              className="h-4 w-4 rounded border-input accent-primary cursor-pointer"
            />
            <label htmlFor="remember" className="text-sm text-muted-foreground select-none">
              Recordarme 30 días
            </label>
          </div>

          {/* Error message */}
          {!error && oidcError && (
            <div role="alert" className="rounded-md border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
              {oidcError}
            </div>
          )}
          {error && (
            <div className="rounded-md border border-destructive/50 bg-destructive/10 px-3 py-2 text-sm text-destructive">
              {error}
            </div>
          )}

          {/* Submit */}
          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? "Iniciando sesión…" : "Iniciar sesión"}
          </button>
        </form>

        {oidc?.enabled && (
          <>
            <div className="my-4 flex items-center gap-3 text-xs text-muted-foreground">
              <span className="h-px flex-1 bg-border" />o<span className="h-px flex-1 bg-border" />
            </div>
            {/* Navegación completa: el proveedor redirige de vuelta al callback de la api. */}
            <a
              href={`${oidc.loginUrl}?${new URLSearchParams({ next: "/dashboard", remember: String(remember) })}`}
              className="block w-full rounded-md border border-border px-4 py-2 text-center text-sm font-medium text-foreground transition-colors hover:bg-muted"
            >
              {oidc.label}
            </a>
          </>
        )}
      </div>
    </div>
  )
}
