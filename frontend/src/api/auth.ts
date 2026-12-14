// Cliente tipado de /ocabra/* — dominio «auth» (REF-15).
// Extraído de api/client.ts; usa la capa HTTP única de api/http.ts.

import { request } from "@/api/http"
import { isRecord } from "@/api/_helpers"
import type {
  AdminApiKey,
  AdminUser,
  ApiKey,
  ApiKeyRequestClass,
  ApiKeyScopeCatalog,
  AuthUser,
  CreateGroupPayload,
  CreateUserPayload,
  Group,
  GroupMember,
  OidcConfig,
  UpdateUserPayload,
  UserRole,
} from "@/types"

export function toAuthUser(raw: unknown): AuthUser {
  const d = isRecord(raw) ? raw : {};
  return {
    id: String(d.id ?? ""),
    username: String(d.username ?? ""),
    email: (d.email ?? null) as string | null,
    role: String(d.role ?? "user") as AuthUser["role"],
    createdAt: String(d.created_at ?? d.createdAt ?? ""),
    oidcLinked: Boolean(d.oidc_linked ?? d.oidcLinked ?? false),
  };
}


export function toAdminUser(raw: unknown): AdminUser {
  const d = isRecord(raw) ? raw : {};
  return {
    id: String(d.id ?? ""),
    username: String(d.username ?? ""),
    email: (d.email ?? null) as string | null,
    role: String(d.role ?? "user") as AdminUser["role"],
    isActive: Boolean(d.is_active ?? d.isActive ?? true),
    createdAt: String(d.created_at ?? d.createdAt ?? ""),
    oidcLinked: Boolean(d.oidc_linked ?? d.oidcLinked ?? false),
    oidcLinkedAt: (d.oidc_linked_at ?? d.oidcLinkedAt ?? null) as string | null,
  };
}


export function toGroupMember(raw: unknown): GroupMember {
  const d = isRecord(raw) ? raw : {};
  return {
    userId: String(d.user_id ?? d.userId ?? d.id ?? ""),
    username: String(d.username ?? ""),
    role: String(d.role ?? "user") as GroupMember["role"],
  };
}


export function toGroup(raw: unknown): Group {
  const d = isRecord(raw) ? raw : {};
  return {
    id: String(d.id ?? ""),
    name: String(d.name ?? ""),
    description: String(d.description ?? ""),
    isDefault: Boolean(d.is_default ?? d.isDefault ?? false),
    grantsAllModels: Boolean(d.grants_all_models ?? d.grantsAllModels ?? false),
    memberCount: Number(d.member_count ?? d.memberCount ?? 0),
    modelCount: Number(d.model_count ?? d.modelCount ?? 0),
    createdAt: String(d.created_at ?? d.createdAt ?? ""),
  };
}


function toMaxRole(value: unknown): UserRole | null {
  return value === "user" || value === "model_manager" || value === "system_admin" ? value : null;
}


export function toApiKey(raw: unknown): ApiKey {
  const d = isRecord(raw) ? raw : {};
  return {
    id: String(d.id ?? ""),
    name: String(d.name ?? ""),
    keyPrefix: String(d.key_prefix ?? d.keyPrefix ?? ""),
    expiresAt: (d.expires_at ?? d.expiresAt ?? null) as string | null,
    lastUsedAt: (d.last_used_at ?? d.lastUsedAt ?? null) as string | null,
    isRevoked: Boolean(d.is_revoked ?? d.isRevoked ?? false),
    createdAt: String(d.created_at ?? d.createdAt ?? ""),
    requestClass: (d.request_class ?? d.requestClass) === "background" ? "background" : "interactive",
    maxRole: toMaxRole(d.max_role ?? d.maxRole),
    scopes: toScopes(d.scopes),
    parentKeyId: (d.parent_key_id ?? d.parentKeyId ?? null) as string | null,
    origin: (d.origin ?? null) as string | null,
  };
}


function toScopes(value: unknown): string[] | null {
  return Array.isArray(value) ? value.map(String) : null;
}


export function toAdminApiKey(raw: unknown): AdminApiKey {
  const d = isRecord(raw) ? raw : {};
  return {
    ...toApiKey(raw),
    userId: String(d.user_id ?? d.userId ?? ""),
    username: String(d.username ?? ""),
  };
}


export const authApiModule = {
  auth: {
    login: async (
      username: string,
      password: string,
      remember?: boolean,
    ): Promise<{ user: AuthUser }> => {
      const raw = await request<Record<string, unknown>>(
        "POST",
        "/ocabra/auth/login",
        {
          username,
          password,
          remember: remember ?? false,
        },
      );
      return { user: toAuthUser(raw.user ?? raw) };
    },

    /**
     * Cierra la sesión. Si se abrió con el proveedor OIDC devuelve la URL de
     * su cierre de sesión, adonde hay que mandar el navegador.
     */
    logout: async (): Promise<{ endSessionUrl: string | null }> => {
      const d = await request<Record<string, unknown> | null>("POST", "/ocabra/auth/logout");
      const url = d && typeof d.end_session_url === "string" ? d.end_session_url : null;
      return { endSessionUrl: url };
    },

    /** Login con OIDC: si está activo y con qué texto (pública). */
    oidcConfig: async (): Promise<OidcConfig> => {
      const d = await request<Record<string, unknown>>("GET", "/ocabra/auth/oidc/config");
      return {
        enabled: Boolean(d.enabled),
        label: String(d.label ?? "Entrar con SSO"),
        loginUrl: String(d.login_url ?? "/ocabra/auth/oidc/login"),
      };
    },

    me: async (): Promise<AuthUser> =>
      toAuthUser(await request<unknown>("GET", "/ocabra/auth/me")),

    listKeys: async (): Promise<ApiKey[]> =>
      (await request<unknown[]>("GET", "/ocabra/auth/keys")).map(toApiKey),

    createKey: async (
      name: string,
      expiresInDays?: number | null,
      requestClass: ApiKeyRequestClass = "interactive",
      maxRole: UserRole | null = null,
      scopes: string[] | null = null,
    ): Promise<ApiKey & { key: string }> => {
      const raw = await request<Record<string, unknown>>(
        "POST",
        "/ocabra/auth/keys",
        {
          name,
          expires_in_days: expiresInDays ?? null,
          request_class: requestClass,
          max_role: maxRole,
          scopes,
        },
      );
      return { ...toApiKey(raw), key: String(raw.key ?? "") };
    },

    /** Cambia los scopes de una clave propia (null = sin límite). */
    setKeyScopes: async (keyId: string, scopes: string[] | null): Promise<ApiKey> =>
      toApiKey(
        await request<unknown>("PATCH", `/ocabra/auth/keys/${encodeURIComponent(keyId)}`, {
          scopes,
        }),
      ),

    /** Catálogo de scopes con nombre, atajos y sintaxis de las reglas. */
    listScopes: async (): Promise<ApiKeyScopeCatalog> => {
      const raw = await request<Record<string, unknown>>("GET", "/ocabra/auth/scopes");
      const scopes = Array.isArray(raw.scopes) ? raw.scopes : [];
      const presets = isRecord(raw.presets) ? raw.presets : {};
      return {
        scopes: scopes.filter(isRecord).map((s) => ({
          id: String(s.id ?? ""),
          label: String(s.label ?? s.id ?? ""),
          description: String(s.description ?? ""),
        })),
        presets: Object.fromEntries(
          Object.entries(presets).map(([k, v]) => [k, Array.isArray(v) ? v.map(String) : []]),
        ),
        endpointRule: String(raw.endpoint_rule ?? ""),
      };
    },

    revokeKey: (keyId: string): Promise<void> =>
      request<void>("DELETE", `/ocabra/auth/keys/${encodeURIComponent(keyId)}`),

    purgeRevokedKeys: (): Promise<{ deleted: number }> =>
      request("DELETE", "/ocabra/auth/keys/revoked"),
  },

  users: {
    list: async (): Promise<AdminUser[]> =>
      (await request<unknown[]>("GET", "/ocabra/users")).map(toAdminUser),
    create: async (data: CreateUserPayload): Promise<AdminUser> =>
      toAdminUser(
        await request<unknown>("POST", "/ocabra/users", {
          username: data.username,
          password: data.password,
          role: data.role,
          email: data.email ?? null,
        }),
      ),
    update: async (id: string, data: UpdateUserPayload): Promise<AdminUser> =>
      toAdminUser(
        await request<unknown>(
          "PATCH",
          `/ocabra/users/${encodeURIComponent(id)}`,
          {
            role: data.role,
            is_active: data.isActive,
            email: data.email,
          },
        ),
      ),
    remove: (id: string): Promise<void> =>
      request<void>("DELETE", `/ocabra/users/${encodeURIComponent(id)}`),
    /** Deshace el vínculo con la identidad OIDC (el próximo login la vuelve a buscar). */
    unlinkOidc: async (id: string): Promise<AdminUser> =>
      toAdminUser(await request<unknown>("DELETE", `/ocabra/users/${id}/oidc`)),
    resetPassword: (id: string, newPassword: string): Promise<void> =>
      request<void>(
        "POST",
        `/ocabra/users/${encodeURIComponent(id)}/reset-password`,
        {
          new_password: newPassword,
        },
      ),
    listKeys: async (id: string): Promise<ApiKey[]> =>
      (
        await request<unknown[]>(
          "GET",
          `/ocabra/users/${encodeURIComponent(id)}/keys`,
        )
      ).map(toApiKey),
    revokeKey: (userId: string, keyId: string): Promise<void> =>
      request<void>(
        "DELETE",
        `/ocabra/users/${encodeURIComponent(userId)}/keys/${encodeURIComponent(keyId)}`,
      ),
    createKeyForUser: async (
      userId: string,
      payload: {
        name: string;
        expiresInDays?: number | null;
        groupId?: string | null;
        requestClass?: ApiKeyRequestClass;
        maxRole?: UserRole | null;
        scopes?: string[] | null;
      },
    ) =>
      request<{
        id: string;
        name: string;
        keyPrefix: string;
        key: string;
        expiresAt: string | null;
        createdAt: string;
        groupId: string | null;
      }>("POST", `/ocabra/users/${encodeURIComponent(userId)}/keys`, {
        name: payload.name,
        expires_in_days: payload.expiresInDays ?? null,
        group_id: payload.groupId ?? null,
        request_class: payload.requestClass ?? "interactive",
        max_role: payload.maxRole ?? null,
        scopes: payload.scopes ?? null,
      }),
    /** Cambia los scopes de una clave de otro usuario (null = sin límite). */
    setKeyScopes: async (userId: string, keyId: string, scopes: string[] | null): Promise<void> => {
      await request<unknown>(
        "PATCH",
        `/ocabra/users/${encodeURIComponent(userId)}/keys/${encodeURIComponent(keyId)}`,
        { scopes },
      );
    },
    /** Cambia el tope de rol de una clave de otro usuario (null = quitarlo). */
    setKeyMaxRole: async (userId: string, keyId: string, maxRole: UserRole | null): Promise<void> => {
      await request<unknown>(
        "PATCH",
        `/ocabra/users/${encodeURIComponent(userId)}/keys/${encodeURIComponent(keyId)}`,
        { max_role: maxRole },
      );
    },
    // Admin "all keys" view + bulk reassignment.
    listAllKeys: async (): Promise<AdminApiKey[]> =>
      (await request<unknown[]>("GET", "/ocabra/api-keys")).map(toAdminApiKey),
    reassignKeys: (
      keyIds: string[],
      targetUserId: string,
    ): Promise<{
      reassigned: number;
      skipped: number;
      failed: Array<{ id: string; error: string }>;
    }> =>
      request("POST", "/ocabra/api-keys/reassign", {
        key_ids: keyIds,
        target_user_id: targetUserId,
      }),
    purgeRevokedKeys: (): Promise<{ deleted: number }> =>
      request("DELETE", "/ocabra/api-keys/revoked"),
  },

  groups: {
    list: async (): Promise<Group[]> =>
      (await request<unknown[]>("GET", "/ocabra/groups")).map(toGroup),
    create: async (data: CreateGroupPayload): Promise<Group> =>
      toGroup(
        await request<unknown>("POST", "/ocabra/groups", {
          name: data.name,
          description: data.description ?? "",
          grants_all_models: data.grantsAllModels ?? false,
        }),
      ),
    remove: (id: string): Promise<void> =>
      request<void>("DELETE", `/ocabra/groups/${encodeURIComponent(id)}`),
    listModels: async (id: string): Promise<string[]> => {
      const raw = await request<unknown[]>(
        "GET",
        `/ocabra/groups/${encodeURIComponent(id)}/models`,
      );
      return raw.map((item) => {
        if (typeof item === "string") return item;
        const r = isRecord(item) ? item : {};
        return String(r.model_id ?? r.modelId ?? r.id ?? item);
      });
    },
    addModel: (id: string, modelId: string): Promise<void> =>
      request<void>("POST", `/ocabra/groups/${encodeURIComponent(id)}/models`, {
        model_id: modelId,
      }),
    removeModel: (id: string, modelId: string): Promise<void> =>
      request<void>(
        "DELETE",
        `/ocabra/groups/${encodeURIComponent(id)}/models/${encodeURIComponent(modelId)}`,
      ),
    listMembers: async (id: string): Promise<GroupMember[]> =>
      (
        await request<unknown[]>(
          "GET",
          `/ocabra/groups/${encodeURIComponent(id)}/members`,
        )
      ).map(toGroupMember),
    addMember: (id: string, userId: string): Promise<void> =>
      request<void>(
        "POST",
        `/ocabra/groups/${encodeURIComponent(id)}/members`,
        {
          user_id: userId,
        },
      ),
    removeMember: (id: string, userId: string): Promise<void> =>
      request<void>(
        "DELETE",
        `/ocabra/groups/${encodeURIComponent(id)}/members/${encodeURIComponent(userId)}`,
      ),
  },

};
