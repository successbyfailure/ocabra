import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { useState } from "react"
import { describe, expect, it, vi } from "vitest"

vi.mock("@/api/client", () => ({
  api: {
    auth: {
      listScopes: vi.fn(async () => ({
        scopes: [
          { id: "read", label: "Solo lectura", description: "GET" },
          { id: "chat", label: "Chat y completions", description: "chat" },
        ],
        presets: {},
        endpointRule: "",
      })),
    },
  },
}))

import { ScopesBadge, ScopesPicker, scopesSummary } from "@/components/auth/ScopesPicker"

function Harness({ initial, spy }: { initial: string[] | null; spy: (v: string[] | null) => void }) {
  const [value, setValue] = useState<string[] | null>(initial)
  return (
    <ScopesPicker
      value={value}
      onChange={(v) => {
        setValue(v)
        spy(v)
      }}
    />
  )
}

describe("scopes de las API keys", () => {
  it("resume los scopes para los listados", () => {
    expect(scopesSummary(null)).toBeNull()
    expect(scopesSummary(["read"])).toBe("solo lectura")
    expect(scopesSummary(["video", "chat", "embeddings", "audio", "images", "models:read"])).toBe("solo inferencia")
    expect(scopesSummary(["chat"])).toBe("solo chat")
    expect(scopesSummary(["chat", "files"])).toBe("2 permisos")
    expect(scopesSummary([])).toBe("sin permisos")
  })

  it("la etiqueta solo sale en claves con scopes", () => {
    const { container, rerender } = render(<ScopesBadge value={null} />)
    expect(container.firstChild).toBeNull()
    rerender(<ScopesBadge value={["read"]} />)
    expect(screen.getByText("solo lectura")).toBeTruthy()
  })

  it("los atajos fijan la lista y «Sin límite» la quita", () => {
    const spy = vi.fn()
    render(<Harness initial={null} spy={spy} />)
    fireEvent.click(screen.getByLabelText(/Solo lectura/))
    expect(spy).toHaveBeenLastCalledWith(["read"])
    fireEvent.click(screen.getByLabelText(/Solo inferencia/))
    expect(spy.mock.lastCall?.[0]).toContain("chat")
    fireEvent.click(screen.getByLabelText(/Sin límite/))
    expect(spy).toHaveBeenLastCalledWith(null)
  })

  it("personalizado combina grupos y endpoints concretos", async () => {
    const spy = vi.fn()
    render(<Harness initial={null} spy={spy} />)
    fireEvent.click(screen.getByLabelText(/Personalizado/))
    expect(spy).toHaveBeenLastCalledWith([])
    await waitFor(() => expect(screen.getByLabelText("Chat y completions")).toBeTruthy())
    fireEvent.click(screen.getByLabelText("Chat y completions"))
    expect(spy).toHaveBeenLastCalledWith(["chat"])
    fireEvent.change(screen.getByLabelText("Endpoints concretos"), {
      target: { value: "POST  /v1/embeddings\n\nGET /ocabra/stats/*" },
    })
    expect(spy).toHaveBeenLastCalledWith(["chat", "POST /v1/embeddings", "GET /ocabra/stats/*"])
  })

  it("una clave existente con reglas abre en personalizado", () => {
    render(<Harness initial={["POST /v1/chat/completions"]} spy={vi.fn()} />)
    expect((screen.getByLabelText(/Personalizado/) as HTMLInputElement).checked).toBe(true)
    expect((screen.getByLabelText("Endpoints concretos") as HTMLTextAreaElement).value).toBe("POST /v1/chat/completions")
  })
})
