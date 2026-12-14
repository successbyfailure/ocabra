// @vitest-environment jsdom
import { render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { beforeEach, describe, expect, it, vi } from "vitest"

const { oidcConfig, state } = vi.hoisted(() => ({
  oidcConfig: vi.fn(),
  state: { user: null as null | { id: string; oidcLinked?: boolean } },
}))
vi.mock("@/api/client", () => ({ api: { auth: { oidcConfig } } }))
vi.mock("@/stores/authStore", () => ({
  useAuthStore: (sel: (s: unknown) => unknown) => sel({ user: state.user, isLoading: false, setUser: vi.fn() }),
}))

import { OidcLinkCard } from "@/components/auth/OidcLinkCard"

const renderAt = (path = "/api-keys") =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <OidcLinkCard />
    </MemoryRouter>,
  )

describe("OidcLinkCard", () => {
  beforeEach(() => {
    oidcConfig.mockReset()
    oidcConfig.mockResolvedValue({ enabled: true, label: "Entrar con Makespace", loginUrl: "/ocabra/auth/oidc/login" })
  })

  it("ofrece vincular a quien no está vinculado", async () => {
    state.user = { id: "u", oidcLinked: false }
    renderAt()
    const link = await screen.findByRole("link", { name: "Vincular cuenta" })
    expect(link.getAttribute("href")).toBe("/ocabra/auth/oidc/login?link=true&next=%2Fapi-keys")
  })

  it("dice que ya está vinculada", async () => {
    state.user = { id: "u", oidcLinked: true }
    renderAt()
    expect(await screen.findByTestId("oidc-linked")).toBeTruthy()
    expect(screen.queryByRole("link")).toBeNull()
  })

  it("muestra por qué falló la vinculación", async () => {
    state.user = { id: "u", oidcLinked: false }
    renderAt("/api-keys?oidc_error=not_a_member")
    expect((await screen.findByRole("alert")).textContent).toContain("socio activo")
  })

  it("sin OIDC no aparece", async () => {
    state.user = { id: "u" }
    oidcConfig.mockResolvedValue({ enabled: false, label: "", loginUrl: "" })
    const { container } = renderAt()
    await Promise.resolve()
    expect(container.textContent).toBe("")
  })
})
