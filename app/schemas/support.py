from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SupportType = Literal["problem", "contact", "feedback", "rating", "feature", "story_request"]

# The answers each form must have (the same keys as HelpPage.tsx's fields marked required).
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "problem": ("area", "what"),
    "contact": ("message",),
    "feedback": ("feedback",),
    "rating": (),
    "feature": ("idea",),
    "story_request": ("idea",),
}

FieldKey = Annotated[str, StringConstraints(min_length=1, max_length=30, pattern=r"^[a-z_]+$")]
FieldValue = Annotated[str, StringConstraints(max_length=2000)]


class SupportCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: SupportType
    # The form's answers by field key; empty ones are dropped.
    fields: dict[FieldKey, FieldValue] = Field(default_factory=dict, max_length=10)
    # Rate App only.
    rating: int | None = Field(default=None, ge=1, le=5)
    app_version: str | None = Field(default=None, max_length=20)
    platform: str | None = Field(default=None, max_length=20)
    os_version: str | None = Field(default=None, max_length=20)
    theme: Literal["dark", "light"] | None = None


class SupportCreated(BaseModel):
    # The number the user is shown ("#12").
    id: int
