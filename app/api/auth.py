import asyncio
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, Response, UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth_dependencies import current_session_id, get_current_user, user_from_subject
from app.core.rate_limit import client_ip, limiter, login_failed, login_locked, login_ok

from app.database.db import get_db
from app.models.refresh_token import RefreshToken
from app.models.account_deletion_feedback import AccountDeletionFeedback
from app.models.user import USER_ACTIVE, USER_DEACTIVATED, USER_PENDING_DELETION, User

from app.schemas.auth import (
    SignupRequest,
    UserResponse,
    LoginRequest,
    LoginResponse,
    RefreshRequest,
    ForgotPasswordRequest,
    ResetPasswordRequest,
    ChangePasswordRequest,
    MessageResponse,
    UpdateProfileRequest,
    DeleteAccountRequest,
    DeleteAccountResponse,
    LoginActivityResponse,
    PushTokenRequest,
)
from app.services import avatar, login_activity, password_reset
from app.services.login_alert import queue_alert
from app.services.push import is_expo_token
from app.services.account_cleanup import DELETE_AFTER_DAYS
from app.services.mailer import send_email
from app.services.welcome_email import WELCOME_SUBJECT, welcome_email_body

from app.core.security import (
    REFRESH_TOKEN_EXPIRE_DAYS,
    REFRESH_TOKEN_TYPE,
    decode_token,
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
)


router =APIRouter(prefix="/auth", tags =["authentication"])

# Checked when the email is unknown, so the reply takes as long as a wrong password.
_DUMMY_HASH = hash_password("not-a-real-password")

# A revoked token sent again within this time is the app's own parallel refresh, not theft.
REUSE_GRACE_S = 30


def _login_again() -> HTTPException:
    return HTTPException(
        status_code=401, detail="Please log in again", headers={"WWW-Authenticate": "Bearer"}
    )


async def _tokens(user: User, db: AsyncSession, sid: int | None = None) -> dict:
    """New access + refresh tokens. The refresh token's jti is saved, so it can be cancelled.
    `sid`: the login (login_activity id) they belong to, carried into both tokens."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    jti = secrets.token_hex(16)
    # The user's old, expired entries are no use any more.
    await db.execute(
        delete(RefreshToken).where(RefreshToken.user_id == user.id, RefreshToken.expires_at < now)
    )
    db.add(RefreshToken(jti=jti, user_id=user.id, expires_at=expires_at))
    await db.flush()
    claims = {"sub": str(user.id)}
    if sid is not None:
        claims["sid"] = sid
    return {
        "access_token": create_access_token(data=claims),
        "refresh_token": create_refresh_token(data={**claims, "jti": jti}, expires_at=expires_at),
        "token_type": "bearer",
        "user": user,
    }


@router.post("/signup", response_model=LoginResponse, status_code=201)
@limiter.limit("3/minute")
async def signup(
    request: Request,
    user: SignupRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    # Saved as login compares it: lowercased, no spaces.
    email=str(user.email).strip().lower()
    name = user.name.strip()
    if len(name) < 3:
        raise HTTPException(status_code=400, detail="Name must be at least 3 characters")

    existing_user =await db.scalar(select(User).where(User.email == email))

    if existing_user:
        raise HTTPException(status_code=400, detail="Email Already Exists")

    # Hashing is slow on purpose: in a thread, so audio streaming never waits on it.
    password_hash = await asyncio.to_thread(hash_password, user.password)
    new_user = User(
        name=name,
        email=email,
        password_hash=password_hash,
    )

    db.add(new_user)

    try:
        await db.commit()
        await db.refresh(new_user)
    except IntegrityError:
        # Two signups with the same email at once: the second one lands here.
        await db.rollback()
        raise HTTPException(status_code=400, detail="Email Already Exists")

    # Only after the account is really saved, and after the reply: a slow or broken mail server
    # never delays or fails the signup (a failure is only logged, see mailer.py).
    background_tasks.add_task(send_email, new_user.email, WELCOME_SUBJECT, welcome_email_body(new_user.name))

    # Signed in straight away: tokens and the user in one reply. The first login: no alert.
    activity = await login_activity.start(db, new_user.id, login_activity.device_info(request, user))
    return await _tokens(new_user, db, activity.id)


@router.post("/login", response_model=LoginResponse,status_code=200)
@limiter.limit("5/minute")
async def login(
    request: Request,
    user: LoginRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    email=str(user.email).strip().lower()
    ip = client_ip(request)
    # Too many wrong passwords for this email from this IP (or from many IPs): wait first.
    blocked = await login_locked(email, ip)
    if blocked:
        raise HTTPException(status_code=429, detail=blocked)

    existing_user = await db.scalar(select(User).where(User.email == email))

    # One message for both cases: the reply never tells whether the email has an account.
    # In a thread: the slow check must not pause the server for everyone else.
    password_ok = await asyncio.to_thread(
        verify_password, user.password, existing_user.password_hash if existing_user else _DUMMY_HASH
    )
    if existing_user is None or not password_ok:
        await login_failed(email, ip)
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    await login_ok(email, ip)

    # Deactivated, or waiting to be deleted (the password was right): the app asks first, then
    # sends reactivate, which opens the account again / cancels the delete.
    restored = None
    now = datetime.now(timezone.utc)
    if existing_user.status == USER_PENDING_DELETION:
        if existing_user.delete_after is not None and existing_user.delete_after <= now:
            # The 7 days are over; the hourly cleanup deletes it soon.
            raise HTTPException(
                status_code=401,
                detail="Invalid email or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not user.reactivate:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "deletion_pending",
                    "message": "Your account will be deleted soon",
                    "delete_after": existing_user.delete_after.isoformat() if existing_user.delete_after else None,
                },
            )
        restored = "deletion_cancelled"
    elif existing_user.status == USER_DEACTIVATED:
        if not user.reactivate:
            raise HTTPException(
                status_code=409,
                detail={"code": "deactivated", "message": "Your account is deactivated"},
            )
        restored = "reactivated"
    if restored:
        existing_user.status = USER_ACTIVE
        existing_user.status_changed_at = now
        existing_user.delete_after = None

    # New-login alert: a device this account never used, while another device is still logged
    # in. Checked before this login is saved, so it doesn't count itself.
    info = login_activity.device_info(request, user)
    alert = await login_activity.is_new_device(
        db, existing_user.id, info.device_id
    ) and await login_activity.other_device_logged_in(db, existing_user.id, info.device_id)
    activity = await login_activity.start(db, existing_user.id, info)
    if alert:
        queue_alert(
            background_tasks,
            user_id=existing_user.id,
            email=existing_user.email,
            name=existing_user.name,
            info=info,
            sid=activity.id,
            at=activity.logged_in_at,
            push_tokens=await login_activity.alert_push_tokens(db, existing_user.id, info.device_id),
        )

    reply = await _tokens(existing_user, db, activity.id)
    reply["account_restored"] = restored
    return reply


@router.post("/refresh", response_model=LoginResponse, status_code=200)
async def refresh(request: Request, body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    # The app calls this when its access token expired: new tokens, no password asked again.
    payload = decode_token(body.refresh_token, REFRESH_TOKEN_TYPE)
    if payload is None:
        raise _login_again()

    jti = payload.get("jti")
    if jti:
        # Each refresh token works once: it is cancelled here and a new one is returned.
        # Locked, so two refreshes with the same token can't both pass.
        saved = await db.scalar(
            select(RefreshToken).where(RefreshToken.jti == jti).with_for_update()
        )
        if saved is None:
            raise _login_again()
        now = datetime.now(timezone.utc)
        if saved.revoked:
            just_rotated = saved.revoked_at and saved.revoked_at > now - timedelta(seconds=REUSE_GRACE_S)
            if not just_rotated:
                # An old token came back: someone has a copy. Log this user out everywhere.
                await db.execute(
                    update(RefreshToken)
                    .where(RefreshToken.user_id == saved.user_id, RefreshToken.revoked.is_(False))
                    .values(revoked=True, revoked_at=now)
                )
                await login_activity.end_all(db, saved.user_id)
                # Saved now: get_db rolls back when the 401 below is raised.
                await db.commit()
                print(f"[auth] refresh token reused for user {saved.user_id}: all sessions revoked", flush=True)
            raise _login_again()
        saved.revoked = True
        saved.revoked_at = now
    # No jti: made before refresh tokens were saved. Accepted once and swapped for a saved one,
    # so a login from before this change keeps working.

    user = await user_from_subject(db, payload["sub"])
    # Deactivated: only a login (with reactivate) opens the account again.
    if user is None or user.status != USER_ACTIVE:
        raise _login_again()

    info = login_activity.device_info(request, body)
    sid = payload.get("sid")
    activity = await login_activity.touch(db, sid, user.id, info) if isinstance(sid, int) else None
    if activity is None:
        # A login from before login_activity (no sid): saved now, from the device the app names.
        activity = await login_activity.start(db, user.id, info)
    return await _tokens(user, db, activity.id)


@router.post("/logout", status_code=204)
async def logout(body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    # Cancels the refresh token; the short-lived access token simply runs out.
    # Always 204: logging out twice, or with an old token, is not an error.
    payload = decode_token(body.refresh_token, REFRESH_TOKEN_TYPE)
    jti = payload.get("jti") if payload else None
    if jti:
        saved = await db.get(RefreshToken, jti)
        if saved is not None and not saved.revoked:
            saved.revoked = True
            saved.revoked_at = datetime.now(timezone.utc)
    sid = payload.get("sid") if payload else None
    if isinstance(sid, int) and payload["sub"].isdigit():
        # Logged out time saved; this device gets no more alerts for the account.
        await login_activity.end(db, sid, int(payload["sub"]))
    return Response(status_code=204)


@router.post("/push-token", status_code=204)
@limiter.limit("10/minute")
async def save_push_token(
    request: Request,
    body: PushTokenRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # The app's Expo push token for this device: where a new-login alert for this account goes.
    if not is_expo_token(body.token):
        raise HTTPException(status_code=400, detail="Not an Expo push token")
    await login_activity.save_push_token(db, user.id, body.device_id, body.token)
    return Response(status_code=204)


@router.get("/login-activity", response_model=list[LoginActivityResponse])
async def get_login_activity(
    user: User = Depends(get_current_user),
    sid: int | None = Depends(current_session_id),
    db: AsyncSession = Depends(get_db),
):
    # The account's latest logins, newest first; `current` marks this device's login.
    rows = await login_activity.recent(db, user.id)
    return [
        LoginActivityResponse.model_validate(row).model_copy(update={"current": row.id == sid})
        for row in rows
    ]


@router.post("/secure-account", response_model=LoginResponse)
@limiter.limit("5/minute")
async def secure_account(
    request: Request,
    user: User = Depends(get_current_user),
    sid: int | None = Depends(current_session_id),
    db: AsyncSession = Depends(get_db),
):
    # New-login alert → "No, secure my account": every other login of the account ends (each
    # device is logged out at its next refresh, within ACCESS_TOKEN_EXPIRE_MINUTES). This device
    # gets new tokens in the reply and stays logged in; the app then opens Change password.
    db_user = await _in_session(db, user)
    await _end_all_logins(db, db_user.id, datetime.now(timezone.utc), keep_sid=sid)
    print(f"[auth] user {db_user.id} secured the account: other logins ended", flush=True)
    return await _tokens(db_user, db, sid)


FORGOT_REPLY = "If this email has an account, a reset code was sent to it"


@router.post("/forgot-password", response_model=MessageResponse, status_code=200)
@limiter.limit("3/minute")
async def forgot_password(
    request: Request,
    body: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    # Step 1: email only. The reply is the same whether or not the email has an account.
    email = str(body.email).strip().lower()
    user = await db.scalar(select(User).where(User.email == email))
    if user is None:
        # Same slow hash as a real code, so the reply takes as long either way.
        await asyncio.to_thread(hash_password, password_reset.new_code())
        return {"detail": FORGOT_REPLY}

    code = await password_reset.create_reset_code(db, user)
    if code is not None:
        # Saved before the email goes out, so the code already works when it arrives.
        await db.commit()
        # Sent after the reply: a slow mail server never delays the request.
        background_tasks.add_task(
            send_email, user.email, "Your Suno Stories reset code", password_reset.reset_email_body(user.name, code)
        )
    return {"detail": FORGOT_REPLY}


@router.post("/reset-password", response_model=MessageResponse, status_code=200)
@limiter.limit("5/minute")
async def reset_password(request: Request, body: ResetPasswordRequest, db: AsyncSession = Depends(get_db)):
    # Step 2: email + code + new password. Logs the user out everywhere; they log in again.
    email = str(body.email).strip().lower()
    try:
        reset_user = await password_reset.reset_password(db, email, body.code, body.new_password)
        await login_activity.end_all(db, reset_user.id)
    except password_reset.ResetError as error:
        # Saved now: the wrong-guess count must stay (get_db rolls back on the 400 below).
        await db.commit()
        raise HTTPException(status_code=400, detail=str(error))
    # The owner proved it: earlier failed logins no longer block them.
    await login_ok(email, client_ip(request))
    return {"detail": "Password changed. Please log in with your new password."}


@router.post("/change-password", response_model=LoginResponse, status_code=200)
@limiter.limit("5/minute")
async def change_password(
    request: Request,
    body: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    sid: int | None = Depends(current_session_id),
    db: AsyncSession = Depends(get_db),
):
    # Logged in: old password + new password. Other phones are logged out; this one gets new
    # tokens in the reply, so it stays logged in.
    try:
        user = await password_reset.change_password(db, current_user.id, body.current_password, body.new_password)
    except password_reset.ResetError as error:
        raise HTTPException(status_code=400, detail=str(error))
    await login_activity.end_all(db, user.id, keep_sid=sid)
    return await _tokens(user, db, sid)


@router.get("/me",response_model=UserResponse)
async def get_current_user_info(current_user:User =Depends(get_current_user)):
    return current_user


@router.post("/deactivate", status_code=204)
@limiter.limit("5/minute")
async def deactivate(
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # My account → Deactivate: the account pauses (voices and stories kept) and every login of
    # it ends, on all phones. Logging in again with reactivate opens it again.
    db_user = await _in_session(db, user)
    now = datetime.now(timezone.utc)
    db_user.status = USER_DEACTIVATED
    db_user.status_changed_at = now
    await _end_all_logins(db, db_user.id, now)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Could not deactivate the account")
    return Response(status_code=204)


@router.post("/delete-account", response_model=DeleteAccountResponse)
@limiter.limit("5/minute")
async def delete_account(
    request: Request,
    body: DeleteAccountRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # My account → Delete account: after the password check, the account is deleted for good in
    # DELETE_AFTER_DAYS (app/services/account_cleanup.py) and every login of it ends. Logging in
    # again before then (with reactivate) cancels the delete.
    db_user = await _in_session(db, user)
    password_ok = await asyncio.to_thread(verify_password, body.password, db_user.password_hash)
    if not password_ok:
        raise HTTPException(status_code=400, detail="Wrong password")
    reason = " ".join(body.reason.split())
    other_text = " ".join(body.other_text.split()) if body.other_text else None
    if not reason:
        raise HTTPException(status_code=400, detail="Please choose a reason")

    now = datetime.now(timezone.utc)
    delete_after = now + timedelta(days=DELETE_AFTER_DAYS)
    db_user.status = USER_PENDING_DELETION
    db_user.status_changed_at = now
    db_user.delete_after = delete_after
    db.add(AccountDeletionFeedback(user_id=db_user.id, reason=reason, other_text=other_text or None))
    await _end_all_logins(db, db_user.id, now)
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Could not delete the account")
    return {"delete_after": delete_after}


async def _end_all_logins(
    db: AsyncSession, user_id: int, now: datetime, keep_sid: int | None = None
) -> None:
    # Every refresh token of the user stops working: each phone is logged out at its next refresh.
    # Their login_activity rows get a logged out time (all but `keep_sid`, the device asking,
    # which gets new tokens in its reply).
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked.is_(False))
        .values(revoked=True, revoked_at=now)
    )
    await login_activity.end_all(db, user_id, keep_sid=keep_sid)


async def _in_session(db: AsyncSession, user: User) -> User:
    # get_current_user loads the user in its own short session, which is closed by now:
    # changes to that copy are never saved. Load it again in this request's session.
    db_user = await db.get(User, user.id)
    if db_user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return db_user


@router.patch("/me", response_model=UserResponse)
@limiter.limit("10/minute")
async def update_profile(
    request: Request,
    body: UpdateProfileRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Edit account: a new name. Spaces tidied (trimmed, runs of spaces become one).
    name = " ".join(body.name.split())
    if len(name) < 3:
        raise HTTPException(status_code=400, detail="Name must be at least 3 characters")
    db_user = await _in_session(db, user)
    db_user.name = name
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Could not save the name")
    return db_user


@router.post("/me/avatar", response_model=UserResponse)
@limiter.limit("10/minute")
async def upload_avatar(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Sets or replaces the profile picture (multipart field "file": JPEG, PNG or WebP, max 5 MB).
    db_user = await _in_session(db, user)
    new_key = await avatar.save(db_user.id, file)
    old_key = db_user.avatar_key
    db_user.avatar_key = new_key
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        await avatar.remove(new_key)
        raise HTTPException(500, "Could not save the picture")
    # Only after the commit: if it had failed, the old picture would still be in use. After the
    # answer is sent, so the user never waits on the bucket.
    background_tasks.add_task(avatar.remove, old_key)
    return db_user


@router.delete("/me/avatar", status_code=204)
async def delete_avatar(
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    db_user = await _in_session(db, user)
    old_key = db_user.avatar_key
    if old_key:
        db_user.avatar_key = None
        try:
            await db.commit()
        except Exception:
            await db.rollback()
            raise HTTPException(500, "Could not remove the picture")
        # The file goes after the answer is sent: the user never waits on the bucket.
        background_tasks.add_task(avatar.remove, old_key)
    return Response(status_code=204)
