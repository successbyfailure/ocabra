import { lazy, Suspense, useEffect, useState } from "react"
import { Routes, Route, Navigate, useLocation } from "react-router"
import { Loader2 } from "lucide-react"
import { useAuth } from "@/hooks/useAuth"
import { Layout } from "@/components/layout/Layout"
import { ProtectedRoute } from "@/components/auth/ProtectedRoute"
import { Login } from "@/pages/Login"
import { Dashboard } from "@/pages/Dashboard"

// REF-18 — code splitting por ruta. Login y Dashboard (la primera pantalla
// tras entrar) van en el bundle inicial; el resto se carga bajo demanda con
// React.lazy, así el arranque no arrastra el editor de modelos, el playground,
// estadísticas, federación, etc. Las páginas exportan con nombre, de ahí el
// ``.then(m => ({ default: ... }))``.
const Models = lazy(() => import("@/pages/Models").then((m) => ({ default: m.Models })))
const ModelEditor = lazy(() => import("@/pages/ModelEditor").then((m) => ({ default: m.ModelEditor })))
const GetModels = lazy(() => import("@/pages/GetModels").then((m) => ({ default: m.GetModels })))
const Playground = lazy(() => import("@/pages/Playground").then((m) => ({ default: m.Playground })))
const Stats = lazy(() => import("@/pages/Stats").then((m) => ({ default: m.Stats })))
const Settings = lazy(() => import("@/pages/Settings").then((m) => ({ default: m.Settings })))
const TrtllmEngines = lazy(() => import("@/pages/TrtllmEngines").then((m) => ({ default: m.TrtllmEngines })))
const Backends = lazy(() => import("@/pages/Backends").then((m) => ({ default: m.Backends })))
const Users = lazy(() => import("@/pages/Users").then((m) => ({ default: m.Users })))
const Groups = lazy(() => import("@/pages/Groups").then((m) => ({ default: m.Groups })))
const ApiKeys = lazy(() => import("@/pages/ApiKeys").then((m) => ({ default: m.ApiKeys })))
const Logs = lazy(() => import("@/pages/Logs").then((m) => ({ default: m.Logs })))
const Sessions = lazy(() => import("@/pages/Sessions").then((m) => ({ default: m.Sessions })))
const Routers = lazy(() => import("@/pages/Routers").then((m) => ({ default: m.Routers })))
const Services = lazy(() => import("@/pages/Services").then((m) => ({ default: m.Services })))
const Batches = lazy(() => import("@/pages/Batches").then((m) => ({ default: m.Batches })))
const Benchmarks = lazy(() => import("@/pages/Benchmarks").then((m) => ({ default: m.Benchmarks })))
const Training = lazy(() => import("@/pages/Training").then((m) => ({ default: m.Training })))
const Federation = lazy(() => import("@/pages/Federation").then((m) => ({ default: m.Federation })))

function RouteFallback() {
  return (
    <div className="flex items-center gap-2 p-6 text-muted-foreground">
      <Loader2 size={16} className="animate-spin" /> Cargando…
    </div>
  )
}

/**
 * The Playground stays mounted once opened: going to another section and
 * back keeps the conversation, a video being generated, the images and the
 * audio (it used to lose them all, 03/12). Only in memory: reloading the page
 * or logging out (the layout unmounts) clears it.
 */
function PersistentPlayground() {
  const active = useLocation().pathname === "/playground"
  const [opened, setOpened] = useState(active)
  useEffect(() => {
    if (active) setOpened(true)
  }, [active])
  if (!opened) return null
  return (
    <div className={active ? undefined : "hidden"} data-testid="playground-keepalive">
      <Suspense fallback={<RouteFallback />}>
        <Playground active={active} />
      </Suspense>
    </div>
  )
}

// ROUTES — Each stream adds its page component here. Do not remove this comment.
export default function App() {
  // Bootstrap auth state once at the application root
  useAuth()

  return (
    <Routes>
      {/* Public route */}
      <Route path="/login" element={<Login />} />

      {/* All protected routes share the app layout */}
      <Route
        path="/*"
        element={
          <ProtectedRoute>
            <Layout>
              <Suspense fallback={<RouteFallback />}>
                <Routes>
                  <Route path="/" element={<Navigate to="/dashboard" replace />} />
                  <Route path="/dashboard" element={<Dashboard />} />
                  <Route path="/models" element={<Models />} />
                  <Route path="/models/edit/*" element={<ModelEditor />} />
                  <Route path="/services" element={<Services />} />
                  {/* Rendered by PersistentPlayground below, kept alive. */}
                  <Route path="/playground" element={null} />
                  <Route path="/stats" element={<Stats />} />
                  <Route path="/settings" element={<Settings />} />
                  <Route path="/api-keys" element={<ApiKeys />} />
                  <Route path="/logs" element={<Logs />} />

                  {/* model_manager+ only */}
                  <Route
                    path="/batches"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <Batches />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/benchmarks"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <Benchmarks />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/training"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <Training />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/models/get"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <GetModels />
                      </ProtectedRoute>
                    }
                  />
                  {/* Old addresses of pages that moved (2026-11-30). */}
                  <Route path="/explore" element={<Navigate to="/models/get" replace />} />
                  <Route path="/agents" element={<Navigate to="/settings?tab=agents" replace />} />
                  <Route path="/mcp-servers" element={<Navigate to="/settings?tab=mcp" replace />} />
                  <Route path="/openai-compat" element={<Navigate to="/settings?tab=openai-compat" replace />} />
                  <Route
                    path="/engines"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <TrtllmEngines />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/backends"
                    element={
                      <ProtectedRoute minRole="system_admin">
                        <Backends />
                      </ProtectedRoute>
                    }
                  />

                  <Route
                    path="/sessions"
                    element={
                      <ProtectedRoute minRole="system_admin">
                        <Sessions />
                      </ProtectedRoute>
                    }
                  />
                  {/* Profiles are managed from each model's card (2026-11-30). */}
                  <Route path="/profiles" element={<Navigate to="/models" replace />} />
                  <Route
                    path="/routers"
                    element={
                      <ProtectedRoute minRole="model_manager">
                        <Routers />
                      </ProtectedRoute>
                    }
                  />

                  {/* system_admin only */}
                  <Route
                    path="/federation"
                    element={
                      <ProtectedRoute minRole="system_admin">
                        <Federation />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/users"
                    element={
                      <ProtectedRoute minRole="system_admin">
                        <Users />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/groups"
                    element={
                      <ProtectedRoute minRole="system_admin">
                        <Groups />
                      </ProtectedRoute>
                    }
                  />
                </Routes>
              </Suspense>
              <PersistentPlayground />
            </Layout>
          </ProtectedRoute>
        }
      />
    </Routes>
  )
}
