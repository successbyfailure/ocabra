"""Which oCabra user an OIDC identity is, and keeping its role in sync.

Follows the Makespace SSO integration contract (any OIDC provider works):

0. **Access** (:func:`check_access`): with ``OIDC_REQUIRED_GROUPS`` /
   ``OIDC_DENIED_GROUPS`` the ``groups`` claim must hold every required group
   and none of the denied ones (Makespace: ``members-active``, not
   ``members-suspended``). Checked on every login and token exchange.
1. A user already linked to this ``(issuer, sub)`` → that one. The identity
   is ``(iss, sub)``, never the email.
2. First time («migrating» the account), per ``OIDC_LINK_BY``:

   * ``email+username`` (default): an existing user whose username is
     ``preferred_username`` **and** whose email is the token's email. The
     email need not be verified for this match (the local accounts were never
     verified either, and the username must match too). When the provider's
     username *is* the email (Makespace), the verified email alone links,
     since there is no separate username to compare. Otherwise never by
     email alone.
   * ``username``: an existing user whose username is ``preferred_username``.
   * ``none``: no automatic linking.

   An existing account that matches only partly (same username or same
   email, not both) is not linked nor duplicated: the login fails with
   ``link_required`` and the person links it from the panel after signing
   in with their password (:func:`link_identity`).
3. No candidate at all → a new user if ``OIDC_AUTO_CREATE`` (role ``user``,
   the default groups of new users, no usable password), otherwise
   ``not_registered``.

Then, with ``OIDC_SYNC_ROLE``, the role is recomputed from the client roles
on every login (``OIDC_ADMIN_ROLES`` → system_admin,
``OIDC_MODEL_MANAGER_ROLES`` → model_manager, otherwise user), and removed
when it disappears; the only exception is the last active system_admin,
never demoted (so a misconfigured realm cannot lock everyone out).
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


def _link_mode() -> str:
    mode = settings.oidc_link_by.strip().lower().replace(" ", "")
    return mode if mode in {"email+username", "username", "none"} else "email+username"


def _claim_groups(claims: dict) -> set[str]:
    raw = claims.get(settings.oidc_groups_claim or "groups")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return set()
    # Keycloak may send full paths ("/members-active").
    return {str(g).strip().lstrip("/") for g in raw if str(g).strip()}


def check_access(claims: dict) -> None:
    """Raise ``not_a_member`` / ``member_suspended`` per the group settings."""
    groups = _claim_groups(claims)
    denied = split_setting(settings.oidc_denied_groups) & groups
    if denied:
        raise OidcError("member_suspended", "This account is suspended in the identity provider")
    missing = split_setting(settings.oidc_required_groups) - groups
    if missing:
        raise OidcError("not_a_member", "This account lacks the group required to use oCabra")


def _verified_email(claims: dict) -> str | None:
    email = claims.get("email")
    if not isinstance(email, str) or "@" not in email:
        return None
    if claims.get("email_verified") is not True:
        return None
    return email.strip()


def _raw_email(claims: dict) -> str | None:
    email = claims.get("email")
    return email.strip() if isinstance(email, str) and "@" in email else None


async def _find_link_candidate(session: AsyncSession, claims: dict):
    """``(user, how)`` to link automatically, ``(None, None)`` if nobody
    matches; ``link_required`` when an account matches only partly."""
    from ocabra.db.auth import User

    name = claims.get("preferred_username")
    name = name.strip() if isinstance(name, str) else ""
    email = _raw_email(claims)
    by_name = (
        (await session.execute(select(User).where(User.username == name))).scalar_one_or_none()
        if name
        else None
    )
    by_email = (
        (
            await session.execute(select(User).where(func.lower(User.email) == email.lower()))
        ).scalar_one_or_none()
        if email
        else None
    )
    # Accounts already tied to another identity are someone else's.
    if by_name is not None and by_name.oidc_subject:
        by_name = None
    if by_email is not None and by_email.oidc_subject:
        raise OidcError(
            "account_conflict", "The oCabra account with this email is linked to another identity"
        )
    mode = _link_mode()
    if mode == "email+username" and by_name is not None and by_name is by_email:
        return by_name, "email+username"
    # Providers that use the email as the username (the Makespace realm does)
    # carry no separate username to compare: a verified email is the match.
    verified = _verified_email(claims)
    if (
        mode == "email+username"
        and by_email is not None
        and verified
        and name.lower() == verified.lower()
    ):
        return by_email, "email"
    if mode == "username" and by_name is not None:
        return by_name, "username"
    if by_name is not None or by_email is not None:
        # Enough for an operator to see why the match was partial (which
        # side matched, and whether the provider vouched for the email).
        logger.info(
            "oidc_link_partial_match",
            provider_username=name or None,
            email_present=bool(claims.get("email")),
            email_verified=claims.get("email_verified"),
            username_match=by_name.username if by_name is not None else None,
            email_match=by_email.username if by_email is not None else None,
        )
        raise OidcError(
            "link_required",
            "An oCabra account looks like yours: sign in with your password and link it",
        )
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


def _fill_email(user, claims: dict):
    """The verified email to copy onto a user that has none."""
    email = _verified_email(claims)
    return email if email and not user.email else None


async def _finish(session: AsyncSession, user, claims: dict):
    from ocabra.db.auth import User

    if not user.is_active:
        raise OidcError("account_disabled", "This oCabra account is disabled")
    email = _fill_email(user, claims)
    if email:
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
    return user


async def resolve_user(session: AsyncSession, claims: dict):
    """The oCabra user for validated provider ``claims`` (linking or creating
    it). Commits.

    Returns:
        ``(user, how)`` — ``how`` is ``"linked"`` (already linked),
        ``"email+username"``/``"username"`` (migrated now) or ``"created"``.

    Raises:
        OidcError: ``not_a_member``, ``member_suspended``,
            ``account_conflict``, ``link_required``, ``account_disabled`` or
            ``not_registered``.
    """
    from ocabra.core.oidc import issuer
    from ocabra.db.auth import User

    check_access(claims)
    iss = issuer()
    sub = str(claims.get("sub") or "")
    if not sub:
        raise OidcError("invalid_token", "Token without subject")

    user = (
        await session.execute(select(User).where(User.oidc_issuer == iss, User.oidc_subject == sub))
    ).scalar_one_or_none()
    how = "linked"
    if user is None:
        user, how = await _find_link_candidate(session, claims)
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
    return await _finish(session, user, claims), how


async def link_identity(session: AsyncSession, user_id, claims: dict):
    """Link the provider identity in ``claims`` to the signed-in user
    ``user_id`` (the person proved both: password session + provider login).
    Commits.

    Raises:
        OidcError: ``not_a_member``/``member_suspended``; ``account_conflict``
            if the identity belongs to another user or this user is linked to
            another identity; ``account_disabled``.
    """
    import uuid as _uuid

    from ocabra.core.oidc import issuer
    from ocabra.db.auth import User

    check_access(claims)
    iss = issuer()
    sub = str(claims.get("sub") or "")
    if not sub:
        raise OidcError("invalid_token", "Token without subject")
    owner = (
        await session.execute(select(User).where(User.oidc_issuer == iss, User.oidc_subject == sub))
    ).scalar_one_or_none()
    user = await session.get(User, _uuid.UUID(str(user_id)))
    if user is None:
        raise OidcError("not_registered", "The signed-in account no longer exists")
    if owner is not None and owner.id != user.id:
        raise OidcError("account_conflict", "This identity is linked to another oCabra account")
    if user.oidc_subject and (user.oidc_issuer, user.oidc_subject) != (iss, sub):
        raise OidcError("account_conflict", "This oCabra account is linked to another identity")
    if owner is None:
        user.oidc_issuer, user.oidc_subject = iss, sub
        user.oidc_linked_at = datetime.now(UTC)
        logger.info("oidc_account_linked", username=user.username, by="session")
    return await _finish(session, user, claims)
