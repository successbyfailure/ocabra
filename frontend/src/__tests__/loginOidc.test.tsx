// @vitest-environment jsdom
import { render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { beforeEach, describe, expect, it, vi } from "vitest"

const { oidcConfig } = vi.hoisted(() => ({ oidcConfig: vi.fn() }))
vi.mock("@/api/client", () => ({ api: { auth: { oidcConfig, login: vi.fn() } } }))
vi.mock("@/stores/authStore", () => ({
  useAuthStore: (sel: (s: unknown) => unknown) =>
    sel({ user: null, isLoading: false, setUser: vi.fn() }),
}))

import { Login, oidcErrorMessage } from "@/pages/Login"

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Login />
    </MemoryRouter>,
  )
}

describe("Login con OIDC", () => {
  beforeEach(() => {
    oidcConfig.mockReset()
  })

  it("ofrece el botón del proveedor junto al formulario cuando está activo", async () => {
    oidcConfig.mockResolvedValue({ enabled: true, label: "Entrar con Keycloak", loginUrl: "/ocabra/auth/oidc/login" })
    renderAt("/login")
    const link = await screen.findByRole("link", { name: "Entrar con Keycloak" })
    expect(link.getAttribute("href")).toBe("/ocabra/auth/oidc/login?next=%2Fdashboard&remember=false")
    // El login con contraseña sigue ahí.
    expect(screen.getByLabelText("Contraseña")).toBeTruthy()
  })

  it("sin OIDC (o servidor antiguo) solo muestra el formulario", async () => {
    oidcConfig.mockImplementation(() => Promise.reject(new Error("404")))
    renderAt("/login")
    expect(await screen.findByLabelText("Contraseña")).toBeTruthy()
    expect(screen.queryByRole("link")).toBeNull()
  })

  it("explica el error con el que vuelve el proveedor", async () => {
    oidcConfig.mockResolvedValue({ enabled: true, label: "SSO", loginUrl: "/ocabra/auth/oidc/login" })
    renderAt("/login?oidc_error=account_conflict")
    expect((await screen.findByRole("alert")).textContent).toContain("vinculado a otra identidad")
  })

  it("traduce los códigos y no inventa para los desconocidos", () => {
    expect(oidcErrorMessage(null)).toBeNull()
    expect(oidcErrorMessage("account_disabled")).toContain("desactivada")
    expect(oidcErrorMessage("raro")).toContain("raro")
  })
})
