// @vitest-environment jsdom
// Página Federación entera (las tarjetas reales; la sección de nube, las reglas
// y los diálogos, que hacen sus propias peticiones, sustituidos).
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  getNode: vi.fn(),
  getPeers: vi.fn(),
  getJoinRequests: vi.fn(),
  getInvites: vi.fn(),
  revokeInvite: vi.fn(),
  patchConfig: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { error: mocks.toastError, success: vi.fn(), info: vi.fn() } }))

vi.mock("@/api/client", () => ({
  api: {
    federation: {
      getNode: mocks.getNode,
      getPeers: mocks.getPeers,
      getJoinRequests: mocks.getJoinRequests,
      getInvites: mocks.getInvites,
      revokeInvite: mocks.revokeInvite,
      testPeer: vi.fn(),
      deletePeer: vi.fn(),
      updatePeer: vi.fn(),
      joinCheck: vi.fn(),
      denyJoinRequest: vi.fn(),
    },
    config: { patch: mocks.patchConfig },
  },
}))

vi.mock("@/components/federation/CloudSection", () => ({ CloudSection: () => <div>stub-nube</div> }))
vi.mock("@/components/federation/RulesEditor", () => ({
  NodeRulesCard: () => <div>stub-reglas-del-nodo</div>,
  PeerRulesDialog: () => null,
}))
vi.mock("@/components/federation/FederationDialogs", () => ({
  JoinDialog: ({ open }: { open: boolean }) => (open ? <div role="dialog">stub-unirse</div> : null),
  InviteDialog: ({ open }: { open: boolean }) => (open ? <div role="dialog">stub-invitar</div> : null),
  ManualPeerDialog: () => null,
  AcceptDialog: () => null,
}))

import { Federation } from "@/pages/Federation"
import type { FederationInvite, FederationJoinRequest, FederationNodeInfo, FederationPeer } from "@/types"

function node(over: Partial<FederationNodeInfo> = {}): FederationNodeInfo {
  return {
    enabled: true,
    node_id: "1234567890abcdef",
    node_name: "hub",
    public_url: "https://ocabra.example.test",
    accept_join_requests: true,
    version: "0.220.0",
    pending_join_requests: 0,
    ...over,
  }
}

function peer(over: Partial<FederationPeer> & { peer_id: string; name: string }): FederationPeer {
  return {
    url: "https://peer.example.test",
    access_level: "full",
    enabled: true,
    online: true,
    last_heartbeat: null,
    gpus: [],
    models: [],
    load: { active_requests: 0, gpu_utilization_avg_pct: 0 },
    connection_mode: "http",
    mode: "swarm",
    notes: null,
    remote_node_id: null,
    local_access_level: null,
    join_state: null,
    join_verification_code: null,
    dial_state: null,
    last_error: null,
    tunnel_connected: false,
    tunnel: null,
    requests_proxied: 0,
    ...over,
  }
}

function request(over: Partial<FederationJoinRequest> = {}): FederationJoinRequest {
  return {
    id: "r1",
    status: "pending",
    mode: "swarm",
    remote_node_id: "n-taller",
    remote_node_name: "taller",
    remote_version: "0.219.0",
    message: "Hola, soy el del taller",
    source_ip: "10.0.0.9",
    gpus: [],
    verification_code: "7Q-4K",
    via_invite: false,
    peer_id: null,
    created_at: null,
    expires_at: null,
    decided_at: null,
    ...over,
  }
}

function invite(over: Partial<FederationInvite> & { id: string; label: string }): FederationInvite {
  return {
    mode: "swarm",
    max_uses: 3,
    uses: 1,
    expires_at: null,
    revoked: false,
    usable: true,
    created_at: null,
    ...over,
  }
}

describe("página Federación", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.getNode.mockResolvedValue(node())
    mocks.getPeers.mockResolvedValue([])
    mocks.getJoinRequests.mockResolvedValue([])
    mocks.getInvites.mockResolvedValue([])
    mocks.patchConfig.mockResolvedValue({})
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("con federación activa pinta nodos, solicitudes, las mías e invitaciones usables", async () => {
    mocks.getPeers.mockResolvedValue([
      peer({ peer_id: "p1", name: "mapache" }),
      peer({ peer_id: "p2", name: "tester-amd", join_state: "pending", join_verification_code: "AB-12" }),
    ])
    mocks.getJoinRequests.mockResolvedValue([request()])
    mocks.getInvites.mockResolvedValue([
      invite({ id: "i1", label: "para-runpod" }),
      invite({ id: "i2", label: "gastada", usable: false, uses: 3 }),
    ])
    render(<Federation />)

    expect(await screen.findByText("mapache")).toBeTruthy()
    expect(screen.getByText("Nodos (1)")).toBeTruthy()
    expect(screen.getByText("Solicitudes pendientes (1)")).toBeTruthy()
    expect(screen.getByText("taller")).toBeTruthy()
    expect(screen.getByText("7Q-4K")).toBeTruthy()
    // Una unión que yo pedí y está pendiente no es un nodo todavía.
    const mine = screen.getByText("Mis solicitudes").closest("section")!
    expect(within(mine).getByText("tester-amd")).toBeTruthy()
    expect(screen.getByText("para-runpod")).toBeTruthy()
    expect(screen.getByText("1/3 usos")).toBeTruthy()
    expect(screen.queryByText("gastada")).toBeNull()
    expect(screen.getByText("https://ocabra.example.test")).toBeTruthy()
    expect(screen.getByText("v0.220.0")).toBeTruthy()
    expect(screen.getByText("id 12345678")).toBeTruthy()
    expect(screen.getByRole("switch", { name: "Federación activada" }).getAttribute("aria-checked")).toBe("true")
    expect(screen.queryByText("stub-reglas-del-nodo")).toBeNull() // ningún peer en modo reglas
  })

  it("activa sin nodos invita a añadir uno", async () => {
    render(<Federation />)
    expect(await screen.findByText("Aún no hay nodos. Invita a uno o únete a otra federación.")).toBeTruthy()
    expect(screen.getByText("Nodos (0)")).toBeTruthy()
    expect(screen.queryByText(/Solicitudes pendientes/)).toBeNull()
    expect(screen.queryByText("Invitaciones activas")).toBeNull()
  })

  it("desactivada no pide peers y ofrece activarla", async () => {
    mocks.getNode.mockResolvedValue(node({ enabled: false, public_url: null }))
    render(<Federation />)

    expect(await screen.findByText("La federación está desactivada")).toBeTruthy()
    expect(mocks.getPeers).not.toHaveBeenCalled()
    expect(screen.queryByRole("button", { name: /Invitar nodo/ })).toBeNull()
    expect(screen.getByText(/sin configurar \(PUBLIC_URL\)/)).toBeTruthy()

    mocks.getNode.mockResolvedValue(node())
    fireEvent.click(screen.getByRole("switch", { name: "Federación activada" }))

    await waitFor(() => expect(mocks.patchConfig).toHaveBeenCalledWith({ federationEnabled: true }))
    expect(await screen.findByText("Nodos (0)")).toBeTruthy()
  })

  it("sin solicitudes de unión avisa de que solo se entra con invitación", async () => {
    mocks.getNode.mockResolvedValue(node({ accept_join_requests: false }))
    render(<Federation />)

    expect(await screen.findByText(/solo pueden entrar con una invitación/)).toBeTruthy()
    fireEvent.click(screen.getByRole("switch", { name: "Aceptar solicitudes de unión" }))
    await waitFor(() =>
      expect(mocks.patchConfig).toHaveBeenCalledWith({ federationAcceptJoinRequests: true }),
    )
  })

  it("un error al guardar un ajuste se avisa", async () => {
    mocks.patchConfig.mockRejectedValue(new Error("403: Role 'system_admin' or higher required"))
    render(<Federation />)

    fireEvent.click(await screen.findByRole("switch", { name: "Federación activada" }))

    await waitFor(() =>
      expect(mocks.toastError).toHaveBeenCalledWith("403: Role 'system_admin' or higher required"),
    )
  })

  it("un error al leer los peers se avisa con el mensaje de la API", async () => {
    mocks.getPeers.mockRejectedValue(new Error("502 Bad Gateway"))
    render(<Federation />)

    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("502 Bad Gateway"))
    expect(screen.queryByText("Cargando…")).toBeNull()
  })

  it("revocar una invitación llama a la API y recarga", async () => {
    mocks.getInvites
      .mockResolvedValueOnce([invite({ id: "i1", label: "para-runpod" })])
      .mockResolvedValue([])
    mocks.revokeInvite.mockResolvedValue(undefined)
    render(<Federation />)

    const row = (await screen.findByText("para-runpod")).parentElement!
    fireEvent.click(within(row).getByRole("button", { name: "Revocar" }))

    await waitFor(() => expect(mocks.revokeInvite).toHaveBeenCalledWith("i1"))
    await waitFor(() => expect(screen.queryByText("para-runpod")).toBeNull())
  })

  it("con un peer en modo reglas enseña las reglas del nodo", async () => {
    mocks.getPeers.mockResolvedValue([peer({ peer_id: "p1", name: "vecino", mode: "rules" })])
    render(<Federation />)
    expect(await screen.findByText("stub-reglas-del-nodo")).toBeTruthy()
  })

  it("se relee cada 5 s y deja de hacerlo al salir", async () => {
    vi.useFakeTimers()
    const { unmount } = render(<Federation />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(mocks.getNode).toHaveBeenCalledTimes(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000)
    })
    expect(mocks.getNode).toHaveBeenCalledTimes(2)

    unmount()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000)
    })
    expect(mocks.getNode).toHaveBeenCalledTimes(2)
  })

  it("«Invitar nodo» abre el diálogo de invitación", async () => {
    render(<Federation />)
    fireEvent.click(await screen.findByRole("button", { name: /Invitar nodo/ }))
    expect(screen.getByRole("dialog").textContent).toBe("stub-invitar")
  })
})
