from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from planmymeals.container import Container
from planmymeals.core.security import InvalidTokenError, decode_access_token
from planmymeals.db.repositories import UserRepo

_bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def current_user_id(
    container: ContainerDep,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "Invalid or missing token", headers={"WWW-Authenticate": "Bearer"}
    )
    if creds is None:
        raise unauthorized
    try:
        user_id = decode_access_token(creds.credentials, container.settings.resolved_jwt_secret)
    except InvalidTokenError as exc:
        raise unauthorized from exc
    async with container.sessionmaker() as session:  # reject tokens of deleted accounts
        if await UserRepo(session).get(user_id) is None:
            raise unauthorized
    return user_id


UserDep = Annotated[str, Depends(current_user_id)]
