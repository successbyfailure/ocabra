"""Which oCabra user an OIDC identity is, and keeping its role in sync.

Order, on every OIDC login and token exchange:

1. A user already linked to this ``(issuer, sub)`` → that one.
2. First time («migrating» the account), per ``OIDC_LINK_BY``:

   * ``email``: a user with the same email, only if the provider says
     ``email_verified``. If that user is already linked to *another* identity
     → refused (``account_conflict``): someone else claims that mailbox.
   * ``username``: a user whose username is ``preferred_username`` and is not
     linked to another identity (if it is, it is a different person with the
     same name: not a match).

   The match gets ``oidc_issuer``/``oidc_subject`` and keeps its password, so
   both logins work.
3. No match → a new user if ``OIDC_AUTO_CREATE`` (role ``user``, the default
   groups of new users, no usable password), otherwise ``not_registered``.

Then, with ``OIDC_SYNC_ROLE``, the role is the one the provider says
(``OIDC_ADMIN_ROLES`` → system_admin, ``OIDC_MODEL_MANAGER_ROLES`` →
model_manager, otherwise user), except that the last active system_admin is
never demoted (so a realm without the roles set up cannot lock everyone out).
A disabled oCabra user stays disabled (``account_disabled``).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ocabra.config import settings
from ocabra.core.oidc import OidcError, role_names, split_setting

logger = structlog.get_logger(__name__)

#: Stored as ``hashed_password`` of users created by OIDC: never a valid bcrypt
#: hash, so the password login fails until an admin sets a password.
NO_PASSWORD = "!oidc-no-password"

_USERNAME_RE = re.compile(r"[^A-Za-z0-9._@-]+")


def mapped_role(claims: dict) -> str:
    """oCabra role the provider grants (``user`` when none matches)."""
    names = role_names(claims)
    if names & split_setting(settings.oidc_admin_roles):
        return "system_admin"
    if names & split_setting(settings.oidc_model_manager_roles):
        return "model_manager"
    return "user"


def _link_methods() -> list[str]:
    return [m for m in (p.strip().lower() for p in settings.oidc_link_by.split(",")) if m]


def _verified_email(claims: dict) -> str | None:
    email = claims.get("email")
    if not isinstance(email, str) or "@" not in email:
        return None
    if claims.get("email_verified") is not True:
        return None
    return email.strip()


async def _find_link_candidate(session: AsyncSession, claims: dict, iss: str, sub: str):
    from ocabra.db.auth import User

    for method in _link_methods():
        if method == "email":
            email = _verified_email(claims)
            if not email:
                continue
            user = (
                await session.execute(select(User).where(func.lower(User.email) == email.lower()))
            ).scalar_one_or_none()
            if user is None:
                continue
            if user.oidc_subject and (user.oidc_subject, user.oidc_issuer) != (sub, iss):
                raise OidcError(
                    "account_conflict",
                    "The oCabra account with this email is linked to another identity",
                )
            return user, "email"
        if method == "username":
            name = claims.get("preferred_username")
            if not isinstance(name, str) or not name.strip():
                continue
            user = (
                await session.execute(select(User).where(User.username == name.strip()))
            ).scalar_one_or_none()
            if user is None or user.oidc_subject:
                continue
            return user, "username"
    return None, None


async def _free_username(session: AsyncSession, wanted: str) -> str:
    from ocabra.db.auth import User

    base = _USERNAME_RE.sub("-", wanted).strip("-.") or "user"
    base = base[:60]
    candidate, n = base, 1
    while (
        await session.execute(select(User.id).where(User.username == candidate))
    ).first() is not None:
        n += 1
        candidate = f"{base}-{n}"
    return candidate


async def _create_user(session: AsyncSession, claims: dict, iss: str, sub: str):
    from ocabra.db.auth import Group, User, UserGroup

    email = _verified_email(claims)
    if (
        email
        and (
            await session.execute(select(User.id).where(func.lower(User.email) == email.lower()))
        ).first()
    ):
        email = None
    wanted = (
        claims.get("preferred_username")
        or (email.split("@")[0] if email else None)
        or f"user-{sub[:8]}"
    )
    user = User(
        username=await _free_username(session, str(wanted)),
        email=email,
        hashed_password=NO_PASSWORD,
        role="user",
        is_active=True,
        oidc_issuer=iss,
        oidc_subject=sub,
        oidc_linked_at=datetime.now(UTC),
    )
    session.add(user)
    await session.flush()
    names = list(dict.fromkeys(settings.new_user_group_names))
    if names:
        groups = (await session.execute(select(Group).where(Group.name.in_(names)))).scalars()
        for group in groups:
            session.add(UserGroup(user_id=user.id, group_id=group.id))
    return user


async def _sync_role(session: AsyncSession, user, claims: dict) -> None:
    from ocabra.db.auth import User

    if not settings.oidc_sync_role:
        return
    role = mapped_role(claims)
    if role == user.role:
        return
    if user.role == "system_admin":
        others = (
            await session.execute(
                select(func.count())
                .select_from(User)
                .where(
                    User.role == "system_admin",
                    User.is_active.is_(True),
                    User.id != user.id,
                )
            )
        ).scalar_one()
        if not others:
            logger.warning(
                "oidc_role_demotion_refused_last_admin",
                username=user.username,
                provider_role=role,
            )
            return
    logger.info("oidc_role_synced", username=user.username, old=user.role, new=role)
    user.role = role


async def resolve_user(session: AsyncSession, claims: dict):
    """The oCabra user for validated provider ``claims`` (linking or creating
    it). Commits.

    Returns:
        ``(user, how)`` — ``how`` is ``"linked"`` (already linked),
        ``"email"``/``"username"`` (migrated now) or ``"created"``.

    Raises:
        OidcError: ``account_conflict``, ``account_disabled`` or
            ``not_registered``.
    """
    from ocabra.core.oidc import issuer
    from ocabra.db.auth import User

    iss = issuer()
    sub = str(claims.get("sub") or "")
    if not sub:
        raise OidcError("invalid_token", "Token without subject")

    user = (
        await session.execute(select(User).where(User.oidc_issuer == iss, User.oidc_subject == sub))
    ).scalar_one_or_none()
    how = "linked"
    if user is None:
        user, how = await _find_link_candidate(session, claims, iss, sub)
        if user is not None:
            if not user.is_active:
                raise OidcError("account_disabled", "This oCabra account is disabled")
            user.oidc_issuer, user.oidc_subject = iss, sub
            user.oidc_linked_at = datetime.now(UTC)
            logger.info("oidc_account_linked", username=user.username, by=how)
        elif settings.oidc_auto_create:
            user = await _create_user(session, claims, iss, sub)
            how = "created"
            logger.info("oidc_account_created", username=user.username)
        else:
            raise OidcError("not_registered", "There is no oCabra account for this identity")
    if not user.is_active:
        raise OidcError("account_disabled", "This oCabra account is disabled")

    # Fill a missing email with the verified one, if nobody else has it.
    email = _verified_email(claims)
    if email and not user.email:
        taken = (
            await session.execute(
                select(User.id).where(func.lower(User.email) == email.lower(), User.id != user.id)
            )
        ).first()
        if not taken:
            user.email = email

    await _sync_role(session, user, claims)
    await session.commit()
    await session.refresh(user)
    return user, how
