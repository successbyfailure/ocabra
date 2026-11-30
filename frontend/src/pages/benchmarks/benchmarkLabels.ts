const SUITE_LABELS: Record<string, string> = {
  "ocabra/rapida": "Chequeo general",
  "ocabra/velocidad": "Velocidad y concurrencia",
  "ocabra/velocidad_embeddings": "Velocidad de embeddings",
  "ocabra/criba_documentos": "Documentos · criba",
  "ocabra/documentos": "Documentos · completo",
  "ocabra/criba_fuentes": "Fuentes · criba",
  "ocabra/fuentes": "Fuentes · completo",
  "ocabra/criba_capacidades": "Capacidades · criba",
  "ocabra/capacidades": "Capacidades · completo",
  "ifeval/criba": "Instrucciones · criba",
  "ifeval/full": "Instrucciones · completo",
  "bfcl/criba_mixta": "Herramientas · criba",
  "bfcl/core": "Herramientas · completo",
  "corrala/criba": "Razonamiento · criba",
  "corrala/llm": "Razonamiento · completo",
  "escriba/criba": "Escritura · criba",
  "escriba/llm": "Escritura · completo",
  "fulcrum/criba": "Orquestación · criba",
  "fulcrum/orquestacion": "Orquestación · completo",
}

export function benchmarkSuiteLabel(app: string, suite: string): string {
  return SUITE_LABELS[`${app}/${suite}`] ?? `${app} · ${suite.replace(/_/g, " ")}`
}

export function benchmarkSuiteKeyLabel(key: string): string {
  const separator = key.indexOf("/")
  return separator < 0 ? key : benchmarkSuiteLabel(key.slice(0, separator), key.slice(separator + 1))
}
