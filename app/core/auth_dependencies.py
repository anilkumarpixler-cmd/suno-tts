from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.db import sessionLocal
from app.models.user import USER_ACTIVE, User

from app.core.security import ACCESS_TOKEN_TYPE, decode_token, token_subject

bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized(detail: str = "Invalid authentication credentials") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


async def user_from_subject(db: AsyncSession, sub: str) -> User | None:
    """The user a token's `sub` names: the user id, or the email in tokens made before that."""
    if sub.isdigit():
        return await db.get(User, int(sub))
    return await db.scalar(select(User).where(User.email == sub))


async def get_current_user(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    # Only an access token: a refresh token opens /auth/refresh and nothing else.
    sub = token_subject(credentials.credentials, ACCESS_TOKEN_TYPE)
    if sub is None:
        raise _unauthorized()

    # A short session of its own: the connection goes back to the pool before the
    # route waits on the GPU, instead of staying open until the request ends.
    async with sessionLocal() as db:
        user = await user_from_subject(db, sub)

    if user is None:
        raise _unauthorized("User not found")
    # Deactivated: an access token made before that stops working at once.
    if user.status != USER_ACTIVE:
        raise _unauthorized("Please log in again")

    return user


def current_session_id(
        credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> int | None:
    """The login (login_activity id, the token's `sid`) the request comes from. None: a token
    made before logins were saved. Use with get_current_user, which checks the token."""
    if credentials is None:
        return None
    payload = decode_token(credentials.credentials, ACCESS_TOKEN_TYPE)
    sid = payload.get("sid") if payload else None
    return sid if isinstance(sid, int) else None
