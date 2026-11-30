from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, ConfigDict


class SignupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8, max_length=50)



class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email:EmailStr
    # No length rule here (that is for signup): a short password is just a wrong password.
    password:str = Field(min_length=1 ,max_length=128)
    # A deactivated account, or one waiting to be deleted, answers 409 first; the app asks, then
    # logs in again with this set (reactivates it / cancels the delete).
    reactivate: bool = False



class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Like login: a short current password is just a wrong one.
    current_password: str = Field(min_length=1, max_length=128)
    # Same rule as signup.
    new_password: str = Field(min_length=8, max_length=50)



class UpdateProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Same rule as signup (checked again after trimming spaces).
    name: str = Field(min_length=1, max_length=50)



class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id:int
    name:str
    email:EmailStr


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    # The signed-in user, so the app needs no extra /auth/me call.
    user: UserResponse
    # Login only: this login ended a pause ("reactivated") or a planned delete
    # ("deletion_cancelled"), so the app can say so. None otherwise.
    account_restored: Literal["reactivated", "deletion_cancelled"] | None = None


class DeleteAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Like login: a short password is just a wrong one.
    password: str = Field(min_length=1, max_length=128)
    # Always deleted after 7 days (unless the user logs in again); there is no delete at once.
    # Still accepted from app builds that send it.
    mode: Literal["later"] = "later"


class DeleteAccountResponse(BaseModel):
    # When the account will be deleted.
    delete_after: datetime


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refresh_token: str



class TokenResponse(BaseModel):
    access_token:str
    token_type:str = "bearer"
