// Instala el firmware grabadora en una placa ESP desde el navegador (WebSerial).
//
// Escribe la imagen de fábrica en 0x0 y la partición NVS (WiFi, URL y token)
// en su sitio, sin borrar el resto de la flash: la NVS ocupa toda su
// partición, así que pisa la configuración que hubiera (la del ESPHome
// anterior incluida).

import { ESPLoader, Transport } from "esptool-js"

export interface FlashProgress {
  /** connecting | writing | restarting */
  stage: "connecting" | "writing" | "restarting"
  /** 0–1 durante la escritura. */
  fraction?: number
}

export function webSerialAvailable(): boolean {
  return typeof navigator !== "undefined" && "serial" in navigator
}

/** Chip que dice esptool («ESP32-S3 (QFN56) (revision v0.2)», «ESP32-PICO-D4
 *  (revision v1.1)») frente al de la placa («ESP32-S3», «ESP32»). «ESP32» a
 *  secas es la familia clásica (D0WD, PICO…), no las S2/S3/C3/H2/P4. */
export function chipMatches(detected: string, expected: string): boolean {
  const norm = (s: string) => s.toUpperCase().replace(/\s+/g, "")
  const chip = norm(detected.split("(")[0])
  const want = norm(expected)
  if (want === "ESP32") return chip.startsWith("ESP32") && !/^ESP32-[SCHP]\d/.test(chip)
  return chip === want
}

export async function flashRecorder({
  factory,
  nvs,
  nvsOffset,
  expectedChip,
  onProgress,
}: {
  factory: Uint8Array
  nvs: Uint8Array
  nvsOffset: number
  expectedChip: string
  onProgress?: (p: FlashProgress) => void
}): Promise<void> {
  if (!webSerialAvailable()) {
    throw new Error("Este navegador no puede conectar con la placa por USB: usa Chrome o Edge en un ordenador.")
  }
  type Port = ConstructorParameters<typeof Transport>[0]
  const serial = (navigator as Navigator & { serial: { requestPort: () => Promise<Port> } }).serial
  const port = await serial.requestPort()
  const transport = new Transport(port, false)
  onProgress?.({ stage: "connecting" })
  try {
    const loader = new ESPLoader({ transport, baudrate: 460800 })
    const detected = await loader.main()
    if (!chipMatches(detected, expectedChip)) {
      throw new Error(`Esa placa es un ${detected.split("(")[0].trim()}, no un ${expectedChip}: elige la placa correcta.`)
    }
    const sizes = [factory.length, nvs.length]
    const total = sizes[0] + sizes[1]
    await loader.writeFlash({
      fileArray: [
        { data: factory, address: 0 },
        { data: nvs, address: nvsOffset },
      ],
      flashMode: "keep",
      flashFreq: "keep",
      flashSize: "keep",
      eraseAll: false,
      compress: true,
      reportProgress: (index, written) => {
        const before = index === 0 ? 0 : sizes[0]
        onProgress?.({ stage: "writing", fraction: Math.min(1, (before + written) / total) })
      },
    })
    onProgress?.({ stage: "restarting" })
    // Reinicio clásico (EN a nivel bajo y soltar). ``loader.after("hard_reset")``
    // solo suelta RTS y la BOX-3 (USB nativo) se quedaba esperando sin
    // arrancar el firmware nuevo hasta reiniciarla a mano.
    await transport.setDTR(false)
    await transport.setRTS(true)
    await new Promise((r) => setTimeout(r, 120))
    await transport.setRTS(false)
  } finally {
    await transport.disconnect().catch(() => undefined)
  }
}
