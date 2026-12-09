// Cliente tipado de /ocabra/training/* — entrenamientos LoRA/QLoRA.

import { request } from "@/api/http"
import { wakewordApi } from "@/api/wakeword"
import type {
  TrainingDataset,
  TrainingJob,
  TrainingJobCreate,
  TrainingOptions,
  TrainingRecipe,
  TrainingStorage,
} from "@/types"

const enc = encodeURIComponent

export const trainingApiModule = {
  training: {
    /** Palabras de activación (microWakeWord → ESPHome). */
    wakeword: wakewordApi,
    options: () => request<TrainingOptions>("GET", "/ocabra/training/options"),
    /** Disco del volumen de entrenamiento y lo que ocupa cada cosa. */
    storage: (refresh = false) => request<TrainingStorage>("GET", `/ocabra/training/storage${refresh ? "?refresh=true" : ""}`),
    recipes: () => request<TrainingRecipe[]>("GET", "/ocabra/training/recipes"),
    datasets: {
      list: () => request<TrainingDataset[]>("GET", "/ocabra/training/datasets"),
      create: (data: { name: string; description?: string | null; recipe: Record<string, unknown> }) =>
        request<TrainingDataset>("POST", "/ocabra/training/datasets", data),
      build: (id: string) => request<TrainingDataset>("POST", `/ocabra/training/datasets/${enc(id)}/build`),
      log: (id: string, tail = 200) =>
        request<{ lines: string[] }>("GET", `/ocabra/training/datasets/${enc(id)}/log?tail=${tail}`),
      sample: (id: string, count = 3) =>
        request<{ examples: Record<string, unknown>[] }>(
          "GET",
          `/ocabra/training/datasets/${enc(id)}/sample?count=${count}`,
        ),
      remove: (id: string) => request<void>("DELETE", `/ocabra/training/datasets/${enc(id)}`),
    },
    jobs: {
      list: () => request<TrainingJob[]>("GET", "/ocabra/training/jobs"),
      get: (id: string) => request<TrainingJob>("GET", `/ocabra/training/jobs/${enc(id)}`),
      create: (data: TrainingJobCreate) => request<TrainingJob>("POST", "/ocabra/training/jobs", data),
      log: (id: string, tail = 300) =>
        request<{ lines: string[] }>("GET", `/ocabra/training/jobs/${enc(id)}/log?tail=${tail}`),
      cancel: (id: string) => request<TrainingJob>("POST", `/ocabra/training/jobs/${enc(id)}/cancel`),
      resume: (id: string) => request<TrainingJob>("POST", `/ocabra/training/jobs/${enc(id)}/resume`, {}),
      createProfile: (id: string, data: { profile_id: string; display_name?: string | null }) =>
        request<{ profileId: string }>("POST", `/ocabra/training/jobs/${enc(id)}/profile`, data),
      remove: (id: string) => request<void>("DELETE", `/ocabra/training/jobs/${enc(id)}`),
    },
  },
}
