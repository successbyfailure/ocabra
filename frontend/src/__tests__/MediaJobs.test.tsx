// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { MusicInterface } from "@/components/playground/MusicInterface"

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })

const job = (over: Record<string, unknown> = {}) => ({
  id: "11111111-2222-3333-4444-555555555555", kind: "music", model: "acestep/turbo", status: "queued",
  label: "30 s · mp3 · instrumental", error: null, mime: null, bytes: null, meta: {}, queuePosition: 1,
  createdAt: new Date().toISOString(), startedAt: null, completedAt: null, expiresAt: null, ...over,
})

describe("trabajos del Playground", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("la música se encola en el servidor y el historial no guarda el prompt", async () => {
    const calls: { url: string; init?: RequestInit }[] = []
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url: String(url), init })
      if (String(url).startsWith("/ocabra/jobs?")) return json({ jobs: [] })
      return json(job(), 202)
    }))
    render(<MusicInterface modelId="acestep/turbo" />)
    fireEvent.change(screen.getByPlaceholderText(/rock indie/), { target: { value: "jazz secreto" } })
    fireEvent.click(screen.getByText("Generar música"))
    await waitFor(() => expect(screen.getByTestId("job-list").textContent).toContain("en cola"))
    const post = calls.find((c) => c.init?.method === "POST")!
    expect(post.url).toMatch(/^\/ocabra\/jobs\/music\?/)
    expect(decodeURIComponent(post.url)).not.toContain("jazz secreto")
    expect(JSON.parse(String(post.init?.body)).prompt).toBe("jazz secreto")
  })

  it("en un nodo sin datos (403) llama al endpoint directamente", async () => {
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: () => "blob:x" }))
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).startsWith("/ocabra/jobs?")) return json({ jobs: [] })
      if (String(url).startsWith("/ocabra/jobs/music")) return json({ detail: { error: { code: "zero_data_mode" } } }, 403)
      expect(String(url)).toBe("/v1/audio/generate")
      expect(init?.method).toBe("POST")
      return new Response(new Blob(["mp3"], { type: "audio/mpeg" }), { status: 200 })
    })
    vi.stubGlobal("fetch", fetchMock)
    render(<MusicInterface modelId="acestep/turbo" />)
    fireEvent.change(screen.getByPlaceholderText(/rock indie/), { target: { value: "algo" } })
    fireEvent.click(screen.getByText("Generar música"))
    await waitFor(() => expect(screen.getByTestId("job-list").textContent).toContain("listo"))
  })
})
