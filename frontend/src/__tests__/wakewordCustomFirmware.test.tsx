import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { InstallBoardDialog } from "@/pages/training/wakeword/devices/InstallBoardDialog"
import type { WakewordBoard } from "@/types/wakeword"

const { boards, create, token, install, firmware } = vi.hoisted(() => ({
  boards: vi.fn(),
  create: vi.fn(),
  token: vi.fn(),
  install: vi.fn(),
  firmware: vi.fn(),
}))
vi.mock("@/api/client", () => ({
  api: { training: { wakeword: { devices: { boards, create, token, install, firmware } } } },
}))

const glados: WakewordBoard = {
  id: "glados-box3",
  label: "GLaDOS (ESP32-S3-BOX-3, firmware propio)",
  chip: "ESP32-S3",
  pins: false,
  available: false,
  version: null,
  tested: false,
  signals: null,
  defaults: null,
  customFirmware: true,
}

describe("placa con firmware propio", () => {
  it("da de alta y muestra URL y token sin pedir WiFi ni instalar", async () => {
    boards.mockResolvedValue([glados])
    create.mockResolvedValue({ id: "d9", name: "GLaDOS", board: "glados-box3" })
    token.mockResolvedValue({ url: "wss://ocabra.example.org/ocabra/training/wakeword/devices/ws", token: "owd_abc" })
    const onInstalled = vi.fn()
    render(<InstallBoardDialog open onOpenChange={() => undefined} onInstalled={onInstalled} />)

    await waitFor(() => expect((screen.getByLabelText("Placa") as HTMLSelectElement).value).toBe("glados-box3"))
    expect(screen.queryByLabelText(/WiFi/)).toBeNull()
    expect(screen.queryByTestId("ww-install-warning")).toBeNull()

    fireEvent.change(screen.getByLabelText("Nombre"), { target: { value: "GLaDOS" } })
    fireEvent.click(screen.getByRole("button", { name: /Dar de alta y generar el token/ }))

    await screen.findByTestId("ww-device-token")
    expect(create).toHaveBeenCalledWith({ name: "GLaDOS", board: "glados-box3" })
    expect(token).toHaveBeenCalledWith("d9")
    expect(screen.getByText("owd_abc")).toBeTruthy()
    expect(screen.getByText(/devices\/ws$/)).toBeTruthy()
    expect(install).not.toHaveBeenCalled()
    expect(firmware).not.toHaveBeenCalled()
    expect(onInstalled).toHaveBeenCalled()
  })
})
