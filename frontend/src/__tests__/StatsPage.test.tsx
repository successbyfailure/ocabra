// @vitest-environment jsdom
// Página Stats entera: qué pide según el rol, qué pinta en sus paneles propios
// (resumen, por usuario, por grupo, log) y qué pasa si falla un endpoint.
// Las gráficas y los paneles que hacen sus propias peticiones se sustituyen.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => {
  const stats = {
    requests: vi.fn(),
    tokens: vi.fn(),
    energy: vi.fn(),
    gpu: vi.fn(),
    performance: vi.fn(),
    overview: vi.fn(),
    byUser: vi.fn(),
    byGroup: vi.fn(),
    byApiKey: vi.fn(),
    recent: vi.fn(),
    my: vi.fn(),
    myGroup: vi.fn(),
    federation: vi.fn(),
    serverPower: vi.fn(),
  }
  return { stats, modelsList: vi.fn() }
})

vi.mock("@/api/client", () => ({ api: { stats: mocks.stats, models: { list: mocks.modelsList } } }))

vi.mock("@/components/stats/RequestsChart", () => ({ RequestsChart: () => null }))
vi.mock("@/components/stats/TokensChart", () => ({ TokensChart: () => null }))
vi.mock("@/components/stats/EnergyPanel", () => ({ EnergyPanel: () => null }))
vi.mock("@/components/stats/GpuUsagePanel", () => ({ GpuUsagePanel: () => null }))
vi.mock("@/components/stats/CostSavingsCard", () => ({ CostSavingsCard: () => <div>stub-ahorro</div> }))
vi.mock("@/components/stats/PerformanceTable", () => ({ PerformanceTable: () => null }))
vi.mock("@/components/stats/ApiKeyPanel", () => ({ ApiKeyPanel: () => null }))
vi.mock("@/components/stats/FederationPanel", () => ({ FederationPanel: () => <div>stub-federacion</div> }))
vi.mock("@/components/stats/AgentsPanel", () => ({ AgentsPanel: () => null }))
vi.mock("@/components/stats/RoutingPanel", () => ({ RoutingPanel: () => null }))
vi.mock("@/components/stats/AccessLogPanel", () => ({ AccessLogPanel: () => <div>stub-accesos</div> }))
vi.mock("@/components/stats/ModelChurnPanel", () => ({ ModelChurnPanel: () => null }))
vi.mock("@/components/stats/BatchPriorityPanel", () => ({ BatchPriorityPanel: () => null }))
vi.mock("@/components/stats/UserDetailPanel", () => ({
  UserDetailPanel: ({ username }: { username: string }) => <div>stub-detalle de {username}</div>,
}))

import { Stats } from "@/pages/Stats"
import { useAuthStore } from "@/stores/authStore"
import type { OverviewStats, UserRole } from "@/types"

const overview = (over: Partial<OverviewStats> = {}): OverviewStats => ({
  totalRequests: 0,
  totalErrors: 0,
  avgDurationMs: 0,
  tokenizedRequests: 0,
  totalInputTokens: 0,
  totalOutputTokens: 0,
  byBackend: [],
  byRequestKind: [],
  ...over,
})

function login(role: UserRole) {
  useAuthStore.setState({
    user: { id: "u", username: "ana", email: null, role, createdAt: "2026-01-01T00:00:00Z" },
  })
}

function withData() {
  mocks.modelsList.mockResolvedValue([{ modelId: "llamacpp_mks/gemma4:26b", displayName: "Gemma 4 26B" }])
  mocks.stats.overview.mockResolvedValue(
    overview({
      totalRequests: 200,
      totalErrors: 5,
      avgDurationMs: 840,
      tokenizedRequests: 180,
      totalInputTokens: 50000,
      totalOutputTokens: 12000,
      byBackend: [{ backendType: "llamacpp_mks", totalRequests: 150, avgLatencyMs: 900, errorRate: 0.02 }],
      byRequestKind: [{ requestKind: "chat", totalRequests: 190, avgLatencyMs: 850, errorRate: 0.01 }],
    } as Partial<OverviewStats>),
  )
  mocks.stats.my.mockResolvedValue(
    overview({ totalRequests: 12, totalErrors: 1, totalInputTokens: 3000, totalOutputTokens: 900, avgDurationMs: 700, estimatedCostUsd: 0.42 }),
  )
  mocks.stats.myGroup.mockResolvedValue({
    groupId: "g1",
    groupName: "makers",
    stats: overview({ totalRequests: 40, totalErrors: 2, tokenizedRequests: 30 }),
  })
  mocks.stats.byUser.mockResolvedValue({
    byUser: [
      { userId: "u1", username: "berta", totalRequests: 77, totalErrors: 3, avgDurationMs: 610, totalInputTokens: 1000, totalOutputTokens: 400, totalEnergyWh: 12.34, estimatedCostUsd: 1.5 },
    ],
  })
  mocks.stats.byGroup.mockResolvedValue({
    byGroup: [
      { groupId: "g1", groupName: "makers", totalRequests: 40, totalErrors: 2, avgDurationMs: 500, totalInputTokens: 10, totalOutputTokens: 20 },
    ],
  })
  mocks.stats.recent.mockResolvedValue({
    requests: [
      { id: "r1", startedAt: "2026-12-23T10:00:00Z", modelId: "gemma4:26b", requestKind: "chat", statusCode: 200, inputTokens: 120, outputTokens: 40, username: "berta", error: null },
      { id: "r2", startedAt: "2026-12-23T10:01:00Z", modelId: "qwen3.8:27b", requestKind: "chat", statusCode: 500, error: "CUDA error: out of memory while allocating the KV cache", username: null },
      { id: "r3", startedAt: "2026-12-23T10:02:00Z", modelId: "whisper", inFlight: true, elapsedMs: 4200, estimatedRemainingMs: 9000 },
    ],
  })
}

function tab(name: string) {
  return screen.getByRole("tab", { name })
}

describe("página Stats", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    const empty: Record<string, unknown> = {
      requests: { totalRequests: 0, errorRate: 0, rejections: 0, avgDurationMs: 0, p50DurationMs: 0, p95DurationMs: 0, series: [] },
      tokens: { totalInputTokens: 0, totalOutputTokens: 0, byBackend: [], byGpu: [], series: [] },
      energy: { totalKwh: 0, estimatedCostEur: 0, byGpu: [] },
      gpu: null,
      performance: { byModel: [] },
      overview: overview(),
      byUser: { byUser: [] },
      byGroup: { byGroup: [] },
      byApiKey: { byApiKey: [] },
      recent: { requests: [] },
      my: overview(),
      myGroup: { groupId: null, groupName: null, stats: overview() },
      federation: { localCount: 0, remoteCount: 0, byNode: [] },
      serverPower: null,
    }
    for (const [name, fn] of Object.entries(mocks.stats)) fn.mockResolvedValue(empty[name])
    mocks.modelsList.mockResolvedValue([])
  })

  afterEach(() => {
    useAuthStore.setState({ user: null })
  })

  it("un gestor ve el resumen global y el suyo con los datos de la API", async () => {
    login("model_manager")
    withData()
    render(<Stats />)

    const global = (await screen.findByText("Overview global")).parentElement!
    expect(within(global).getByText("200")).toBeTruthy()
    expect(within(global).getByText("Errores: 5 (2.5%)")).toBeTruthy()
    expect(within(global).getByText("llamacpp_mks")).toBeTruthy()
    expect(within(global).getByText("150 req · 900 ms · 2.0% err")).toBeTruthy()
    expect(within(global).getByText("190 req · 850 ms · 1.0% err")).toBeTruthy()
    const mine = screen.getByText("Mis estadisticas").parentElement!
    expect(within(mine).getByText("12")).toBeTruthy()
    expect(within(mine).getByText("Equiv. OpenAI: $0.42")).toBeTruthy()
    expect(screen.getByText("Mi grupo — makers")).toBeTruthy()
    // Las pestañas de gestión están; la de accesos es solo de admin.
    for (const name of ["Modelos", "Usuarios", "Grupos", "API Keys", "Lotes", "Cargas", "Routing", "Agents", "Log"]) {
      expect(tab(name)).toBeTruthy()
    }
    expect(screen.queryByRole("tab", { name: "Accesos" })).toBeNull()
    expect(screen.queryByRole("tab", { name: "Federacion" })).toBeNull() // sin tráfico federado
  })

  it("un usuario normal solo pide lo suyo y no ve nada global", async () => {
    login("user")
    withData()
    render(<Stats />)

    expect(await screen.findByText("Mis estadisticas")).toBeTruthy()
    for (const name of ["overview", "byUser", "byGroup", "byApiKey", "recent", "requests", "tokens", "performance", "federation"]) {
      expect(mocks.stats[name as keyof typeof mocks.stats]).not.toHaveBeenCalled()
    }
    expect(mocks.stats.my).toHaveBeenCalled()
    expect(screen.queryByText("Overview global")).toBeNull()
    expect(screen.getAllByRole("tab").map((t) => t.textContent)).toEqual(["Resumen"])
  })

  it("un admin tiene además la pestaña de accesos", async () => {
    login("system_admin")
    render(<Stats />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: "Accesos" }))
    expect(await screen.findByText("stub-accesos")).toBeTruthy()
  })

  it("sin tráfico los paneles dicen «Sin datos» y quien no tiene grupo lo ve", async () => {
    login("model_manager")
    render(<Stats />)

    const global = (await screen.findByText("Overview global")).parentElement!
    expect(within(global).getAllByText("Sin datos")).toHaveLength(2)
    expect(screen.getByText("No perteneces a ningun grupo.")).toBeTruthy()
    fireEvent.mouseDown(tab("Usuarios"))
    expect(within(screen.getByText("Stats por usuario").parentElement!).getByText("Sin datos")).toBeTruthy()
    fireEvent.mouseDown(tab("Log"))
    expect(within(screen.getByText("Log de peticiones").parentElement!).getByText("Sin datos")).toBeTruthy()
  })

  it("si falla un endpoint los demás paneles se pintan igual", async () => {
    login("model_manager")
    withData()
    mocks.stats.overview.mockRejectedValue(new Error("500"))
    mocks.stats.byUser.mockRejectedValue(new Error("500"))
    render(<Stats />)

    const mine = (await screen.findByText("Mis estadisticas")).parentElement!
    expect(within(mine).getByText("12")).toBeTruthy()
    expect(screen.getByText("Mi grupo — makers")).toBeTruthy()
    fireEvent.mouseDown(tab("Grupos"))
    expect(await screen.findByText("makers", { selector: "td" })).toBeTruthy()
  })

  it("por usuario: tabla con sus cifras y detalle al pulsar la fila", async () => {
    login("model_manager")
    withData()
    render(<Stats />)

    fireEvent.mouseDown(await screen.findByRole("tab", { name: "Usuarios" }))
    const row = screen.getByText("berta").closest("tr")!
    expect(within(row).getByText("77")).toBeTruthy()
    expect(within(row).getByText("610 ms")).toBeTruthy()
    expect(within(row).getByText("12.3")).toBeTruthy()
    expect(within(row).getByText("$1.50")).toBeTruthy()

    fireEvent.click(row)
    expect(screen.getByText("stub-detalle de berta")).toBeTruthy()
    fireEvent.click(row)
    expect(screen.queryByText("stub-detalle de berta")).toBeNull()
  })

  it("el log enseña tokens, el error recortado y las peticiones en vuelo", async () => {
    login("model_manager")
    withData()
    render(<Stats />)

    fireEvent.mouseDown(await screen.findByRole("tab", { name: "Log" }))
    const ok = screen.getByText("gemma4:26b").closest("tr")!
    expect(within(ok).getByText("120 → 40")).toBeTruthy()
    expect(within(ok).getByText("200")).toBeTruthy()
    const failed = screen.getByText("qwen3.8:27b").closest("tr")!
    expect(within(failed).getByText("Error: CUDA error: out of memory while allocati")).toBeTruthy()
    const live = screen.getByText("whisper").closest("tr")!
    expect(within(live).getByText("En vuelo")).toBeTruthy()
    expect(within(live).getByText("4s")).toBeTruthy()
    expect(within(live).getByText("~9s restantes")).toBeTruthy()
    expect(mocks.stats.recent).toHaveBeenCalledWith(20)
  })

  it("con tráfico federado aparece su pestaña", async () => {
    login("model_manager")
    mocks.stats.federation.mockResolvedValue({ localCount: 10, remoteCount: 3, byNode: [] })
    render(<Stats />)

    fireEvent.mouseDown(await screen.findByRole("tab", { name: "Federacion" }))
    expect(await screen.findByText("stub-federacion")).toBeTruthy()
  })

  it("pide todo con el mismo rango de fechas", async () => {
    login("model_manager")
    render(<Stats />)
    await screen.findByText("Overview global")

    const params = mocks.stats.overview.mock.calls[0][0] as { from: string; to: string; modelId?: string }
    expect(new Date(params.to).getTime()).toBeGreaterThan(new Date(params.from).getTime())
    expect(params.modelId).toBeUndefined()
    for (const name of ["requests", "tokens", "energy", "byUser", "my"] as const) {
      expect(mocks.stats[name]).toHaveBeenCalledWith(params)
    }
    await waitFor(() => expect(mocks.stats.serverPower).toHaveBeenCalled())
  })
})
