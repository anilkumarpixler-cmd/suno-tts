
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.db import get_db
from app.models.story import Story
from app.schemas.story import StoryCreate, StoryListItem, StoryResponse

router = APIRouter(prefix="/stories", tags=["Stories"])


# Create a story
@router.post("/", response_model=StoryResponse, status_code=201)
async def create_story(
    story_data: StoryCreate,
    db: AsyncSession = Depends(get_db),
):
    new_story = Story(
        # id=story_data.id,
        age=story_data.age,
        language=story_data.language,
        title=story_data.title,
        content=story_data.content,
        story_type=story_data.story_type,
        narrator_id=story_data.narrator_id,
    )

    try:
        db.add(new_story)
        await db.commit()
        await db.refresh(new_story)
        return new_story
    except Exception:
        await db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to save the story.",
        )


# List stories, newest first, one page at a time (no text: see get_story)
@router.get("/", response_model=list[StoryListItem])
async def list_stories(
    limit: int = Query(default=5, ge=1, le=5),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    try:
        result = await db.execute(
            select(
                Story.id,
                Story.title,
                Story.age,
                Story.language,
                Story.story_type,
                Story.created_at,
            )
            # id breaks ties, so a page never repeats or skips a story with the same created_at.
            .order_by(Story.created_at.desc(), Story.id.desc())
            .limit(limit)
            .offset(offset)
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to load the stories.",
        )
    return result.mappings().all()


# Get one story by ID
@router.get("/{story_id}", response_model=StoryResponse)
async def get_story(
    story_id: int,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Story).where(Story.id == story_id)
    )
    story = result.scalar_one_or_none()

    if story is None:   
        raise HTTPException(
            status_code=404,
            detail="Story not found.",
        )

    return story
