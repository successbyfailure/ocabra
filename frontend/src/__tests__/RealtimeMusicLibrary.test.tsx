// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const { list, rename, admin } = vi.hoisted(() => ({
  list: vi.fn(),
  rename: vi.fn(),
  admin: { value: true },
}))

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock("@/api/realtimeMusic", () => ({
  realtimeMusicApi: { list, rename, upload: vi.fn(), remove: vi.fn(), audio: vi.fn() },
}))
vi.mock("@/stores/authStore", () => ({
  useAuthStore: (sel: (s: { hasRole: (r: string) => boolean }) => unknown) =>
    sel({ hasRole: () => admin.value }),
}))

import { RealtimeMusicLibrary } from "@/components/settings/RealtimeMusicLibrary"

const LIB = {
  tracks: [{ name: "Ascensor", seconds: 75, bytes: 1 }],
  maxBytes: 20 * 1024 * 1024,
  extensions: [".mp3", ".wav"],
}

describe("RealtimeMusicLibrary", () => {
  beforeEach(() => {
    list.mockResolvedValue(LIB)
  })

  it("lists tracks, tells the settings their names and lets an admin rename", async () => {
    admin.value = true
    const onChange = vi.fn()
    rename.mockResolvedValue({ ...LIB, tracks: [{ name: "Jazz", seconds: 75, bytes: 1 }] })
    render(<RealtimeMusicLibrary onChange={onChange} />)
    expect(await screen.findByText("Ascensor")).toBeTruthy()
    expect(screen.getByText("1:15")).toBeTruthy()
    expect(onChange).toHaveBeenCalledWith(["Ascensor"])
    expect(screen.getByText("Subir pista")).toBeTruthy()
    fireEvent.click(screen.getByLabelText("Renombrar Ascensor"))
    const input = screen.getByLabelText("Nuevo nombre de Ascensor")
    fireEvent.change(input, { target: { value: "Jazz" } })
    fireEvent.keyDown(input, { key: "Enter" })
    await waitFor(() => expect(rename).toHaveBeenCalledWith("Ascensor", "Jazz"))
    expect(await screen.findByText("Jazz")).toBeTruthy()
  })

  it("only lets others listen", async () => {
    admin.value = false
    render(<RealtimeMusicLibrary />)
    expect(await screen.findByText("Ascensor")).toBeTruthy()
    expect(screen.queryByText("Subir pista")).toBeNull()
    expect(screen.queryByLabelText("Borrar Ascensor")).toBeNull()
    expect(screen.getByLabelText("Escuchar Ascensor")).toBeTruthy()
  })
})
