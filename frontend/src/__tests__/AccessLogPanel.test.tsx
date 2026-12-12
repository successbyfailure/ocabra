// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

const { accessLog } = vi.hoisted(() => ({ accessLog: vi.fn() }))
vi.mock("@/api/client", () => ({ api: { accessLog } }))

import { AccessLogPanel } from "@/components/stats/AccessLogPanel"

describe("AccessLogPanel", () => {
  it("shows who did what, from which IP and on which service, and filters by user", async () => {
    accessLog.mockResolvedValue({
      total: 2,
      items: [
        {
          id: "1", at: "2026-12-12T11:58:31Z", source: "gateway", event: "action", userId: "u1",
          username: "alice", clientIp: "79.117.11.114", method: "POST", path: "/api/prompt",
          service: "comfyui", status: 200, userAgent: "Firefox",
        },
        {
          id: "2", at: "2026-12-12T12:01:10Z", source: "gateway", event: "login_failed", userId: null,
          username: "bob", clientIp: "79.117.11.114", method: "POST", path: "/ocabra/auth/login",
          service: null, status: 401, userAgent: null,
        },
      ],
    })
    render(<AccessLogPanel from="2026-12-12T00:00:00Z" to="2026-12-13T00:00:00Z" />)

    expect(await screen.findByText("alice")).toBeTruthy()
    expect(screen.getAllByText("79.117.11.114")).toHaveLength(2)
    expect(screen.getByText("ComfyUI")).toBeTruthy()
    expect(screen.getByText("POST /api/prompt")).toBeTruthy()
    expect(screen.getByRole("cell", { name: "Login fallido" })).toBeTruthy()

    fireEvent.change(screen.getByLabelText("Filtrar por usuario"), { target: { value: "alice" } })
    await waitFor(() =>
      expect(accessLog).toHaveBeenLastCalledWith(expect.objectContaining({ username: "alice", offset: 0 })),
    )
  })
})
