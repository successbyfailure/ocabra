// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { PoolingInterface } from "@/components/playground/PoolingInterface"

const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })

describe("PoolingInterface", () => {
  afterEach(() => vi.unstubAllGlobals())

  it("solo ofrece los modos que sabe hacer el modelo", () => {
    render(<PoolingInterface modelId="m" embeddingsCapable scoreCapable={false} rerankCapable classificationCapable={false} />)
    const modes = screen.getAllByRole("tab").map((t) => t.textContent)
    expect(modes).toEqual(["Similitud", "Rerank"])
  })

  it("calcula la similitud entre textos con /v1/embeddings", async () => {
    const fetchMock = vi.fn(async () =>
      json({ data: [{ index: 0, embedding: [1, 0] }, { index: 1, embedding: [1, 0] }, { index: 2, embedding: [0, 1] }] }),
    )
    vi.stubGlobal("fetch", fetchMock)
    render(<PoolingInterface modelId="m" embeddingsCapable scoreCapable={false} rerankCapable={false} classificationCapable={false} />)
    fireEvent.change(screen.getByLabelText("Textos"), { target: { value: "a\nb\nc" } })
    fireEvent.click(screen.getByText("Calcular"))
    const table = await screen.findByTestId("similarity")
    expect(String((fetchMock.mock.calls[0] as unknown[])[0])).toContain("/v1/embeddings")
    expect(table.textContent).toContain("2 dimensiones")
    expect(table.textContent).toContain("1.00")
    expect(table.textContent).toContain("0.00")
  })

  it("ordena los documentos del rerank por relevancia", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ results: [{ index: 0, relevance_score: 0.1 }, { index: 1, relevance_score: 0.9 }] })))
    render(<PoolingInterface modelId="m" embeddingsCapable={false} scoreCapable={false} rerankCapable classificationCapable={false} />)
    fireEvent.change(screen.getByLabelText("Documentos"), { target: { value: "poco\nmucho" } })
    fireEvent.click(screen.getByText("Calcular"))
    await waitFor(() => expect(screen.getByTestId("ranked").textContent).toMatch(/^0\.900mucho/))
  })
})
