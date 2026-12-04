from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field, ConfigDict, computed_field

from app.services import avatar


class DeviceFields(BaseModel):
    """The device a login comes from (saved in login_activity). All optional: an older app sends none."""
    model_config = ConfigDict(extra="forbid")
    # The app's random id for this phone / browser (deviceId.ts).
    device_id: str | None = Field(default=None, max_length=64)
    # e.g. "OnePlus CPH2619 · Android 15", "Chrome on Windows".
    device_name: str | None = Field(default=None, max_length=100)
    platform: str | None = Field(default=None, max_length=20)
    # Still sent by the app; accepted and not saved.
    device_type: str | None = Field(default=None, max_length=20)
    # "City, Region, Country" from the phone's GPS when the user allowed location (loginLocation.ts).
    # Not sent → the location of the login's IP (app/services/geo.py).
    location: str | None = Field(default=None, max_length=120)


class SignupRequest(DeviceFields):
    name: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8, max_length=50)



class LoginRequest(DeviceFields):
    email:EmailStr
    # No length rule here (that is for signup): a short password is just a wrong password.
    password:str = Field(min_length=1 ,max_length=128)
    # The user agreed to reactivate a deactivated account, or to cancel a planned delete
    # (the first try answered 409).
    reactivate: bool = False



class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id:int
    name:str
    email:EmailStr
    # Read from the User row but not sent: the app gets avatar_url instead.
    avatar_key: str | None = Field(default=None, exclude=True)

    @computed_field
    @property
    def avatar_url(self) -> str | None:
        # A signed link to the profile picture (valid 1 hour), None when the user has none.
        return avatar.url_for(self.avatar_key)


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    # The signed-in user, so the app needs no extra /auth/me call.
    user: UserResponse
    # Login only: "reactivated" when this login ended a Deactivate, "deletion_cancelled" when it
    # cancelled a planned delete.
    account_restored: Literal["reactivated", "deletion_cancelled"] | None = None


class RefreshRequest(DeviceFields):
    # The device fields are used only for a login made before login_activity (its token has no
    # sid): it gets its row on the first refresh.
    refresh_token: str


class PushTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # ExponentPushToken[...]
    token: str = Field(min_length=10, max_length=200)
    device_id: str = Field(min_length=1, max_length=64)


class LoginActivityResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    device_name: str
    platform: str | None
    location: str | None
    logged_in_at: datetime
    last_seen_at: datetime
    logged_out_at: datetime | None
    # The login this request comes from.
    current: bool = False



class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr
    code: str = Field(pattern=r"^\d{6}$")
    # Same rule as signup.
    new_password: str = Field(min_length=8, max_length=50)


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Same name the app sends (authApi.ts changePasswordRequest).
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=50)


class UpdateProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # The 3-character rule is checked after spaces are tidied (in the route).
    name: str = Field(min_length=1, max_length=50)


class DeleteAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=128)
    # Why the user leaves (the Delete account page's list). Stored in account_deletion_feedback.
    reason: str = Field(min_length=1, max_length=100)
    # Only with the reason "Other".
    other_text: str | None = Field(default=None, max_length=200)


class DeleteAccountResponse(BaseModel):
    # When the account is deleted for good, unless the user logs in before.
    delete_after: datetime


class MessageResponse(BaseModel):
    detail: str


class TokenResponse(BaseModel):
    access_token:str
    token_type:str = "bearer"
