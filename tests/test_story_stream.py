import asyncio
import threading

import pytest
import redis
import redis.asyncio as aioredis

from app.core.redis import REDIS_URL
from app.services import gpu_queue, story_stream
from app.services.story_stream import story_cache_key, wait_for_story_file

TEST_PREFIX = "test:gpu"


def _redis_reachable() -> bool:
    if not REDIS_URL:
        return False
    try:
        return bool(redis.from_url(REDIS_URL, socket_connect_timeout=1).ping())
    except Exception:
        return False


REDIS_UP = _redis_reachable()


def _clear_test_keys() -> None:
    client = redis.from_url(REDIS_URL)
    keys = list(client.scan_iter(f"{TEST_PREFIX}:*"))
    if keys:
        client.delete(*keys)


@pytest.fixture(
    autouse=True,
    params=["memory", pytest.param("redis", marks=pytest.mark.skipif(not REDIS_UP, reason="Redis not reachable"))],
)
def queue_backend(request, monkeypatch):
    """Every test runs on the memory queue, then on the Redis queue (own keys, removed after)."""
    # Each asyncio.run has its own loop: no GPU loop or job may carry over from another test.
    # These tests are written for 2 GPU slots, whatever GPU_SLOTS is in .env.
    monkeypatch.setattr(story_stream, "GPU_COUNT", 2)
    monkeypatch.setattr(story_stream, "_work", None)
    monkeypatch.setattr(story_stream, "_gpu_tasks", [])
    monkeypatch.setattr(story_stream, "_jobs", {})
    monkeypatch.setattr(story_stream, "_workers", {})
    if request.param == "memory":
        monkeypatch.setattr(story_stream, "_queue", gpu_queue.MemoryQueue())
        yield "memory"
        return
    _clear_test_keys()
    client = aioredis.from_url(REDIS_URL, decode_responses=True)
    queue = gpu_queue.RedisQueue(client, TEST_PREFIX, on_fail=story_stream._queue_failed)
    monkeypatch.setattr(story_stream, "_queue", queue)
    yield "redis"
    _clear_test_keys()


def test_story_cache_key_is_stable() -> None:
    first = story_cache_key("A story for testing.", "voice-1", "English", "voice-v2")
    second = story_cache_key("A story for testing.", "voice-1", "English", "voice-v2")
    assert first == second
    assert first


def test_story_cache_key_changes_for_voice_or_story() -> None:
    base = story_cache_key("A story for testing.", "voice-1", "English", "voice-v2")
    voice_change = story_cache_key("A story for testing.", "voice-2", "English", "voice-v2")
    story_change = story_cache_key("Different story text.", "voice-1", "English", "voice-v2")
    assert base != voice_change
    assert base != story_change


def _stream_dir(tmp_path, monkeypatch, key: str):
    monkeypatch.setattr(story_stream, "TTS_DIR", tmp_path)
    directory = story_stream.story_stream_dir(key)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_wait_for_story_file_ready(tmp_path, monkeypatch) -> None:
    chunk = _stream_dir(tmp_path, monkeypatch, "k1") / "chunk_0.wav"
    chunk.write_bytes(b"RIFF")
    assert asyncio.run(wait_for_story_file("k1", chunk, 1.0)) == "ready"


def test_wait_for_story_file_failed(tmp_path, monkeypatch) -> None:
    directory = _stream_dir(tmp_path, monkeypatch, "k2")
    (directory / "error.txt").write_text("colab down", encoding="utf-8")
    assert asyncio.run(wait_for_story_file("k2", directory / "chunk_0.wav", 1.0)) == "failed"


def test_wait_for_story_file_pending_after_timeout(tmp_path, monkeypatch) -> None:
    directory = _stream_dir(tmp_path, monkeypatch, "k3")
    assert asyncio.run(wait_for_story_file("k3", directory / "chunk_0.wav", 0.3)) == "pending"


def test_wait_for_story_file_sees_file_written_while_waiting(tmp_path, monkeypatch) -> None:
    chunk = _stream_dir(tmp_path, monkeypatch, "k4") / "chunk_1.wav"

    async def scenario() -> str:
        async def write_later() -> None:
            await asyncio.sleep(0.3)
            chunk.write_bytes(b"RIFF")

        writer = asyncio.create_task(write_later())
        status = await wait_for_story_file("k4", chunk, 5.0)
        await writer
        return status

    assert asyncio.run(scenario()) == "ready"


def test_cancel_story_stream_stops_worker_without_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(story_stream, "TTS_DIR", tmp_path)

    async def fake_chunk(chunk_text, language, prompt_wav_path, is_last) -> bytes:
        # The first START_CHUNKS are quick: a play request waits for them.
        if chunk_text.startswith(("First", "Second")):
            return b"RIFF"
        await asyncio.sleep(30)  # stands in for a slow Colab chunk
        return b"RIFF"

    monkeypatch.setattr(story_stream, "generate_story_chunk_audio", fake_chunk)
    monkeypatch.setattr(story_stream, "chunk_story", lambda text: ["First chunk.", "Second chunk.", "Third chunk."])

    async def scenario() -> None:
        output = await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav")
        key = output["key"]
        worker = story_stream._workers[key]
        await asyncio.sleep(0.05)
        assert story_stream.cancel_story_stream(key) is True
        await asyncio.gather(worker, return_exceptions=True)
        assert worker.cancelled()
        assert key not in story_stream._workers
        assert story_stream.story_stream_error(key) is None
        assert story_stream.story_stream_chunk_exists(key, 0)
        assert story_stream.story_stream_chunk_exists(key, 1)
        assert not story_stream.story_stream_chunk_exists(key, 2)
        # Nothing left to cancel.
        assert story_stream.cancel_story_stream(key) is False

    asyncio.run(scenario())


def _fresh_scheduler(tmp_path, monkeypatch) -> None:
    # Each asyncio.run has its own loop: start every test with an empty queue and no workers.
    # The queue, GPU loops, jobs and workers are reset by the queue_backend fixture.
    monkeypatch.setattr(story_stream, "TTS_DIR", tmp_path)
    monkeypatch.setattr(story_stream, "_plays", {})
    monkeypatch.setattr(story_stream, "_cancelled_plays", story_stream.OrderedDict())
    # No bucket or database: "already made" is only the local final.wav here.
    monkeypatch.setattr(story_stream.storage, "storage_configured", lambda: False)
    monkeypatch.setattr(story_stream, "_play_devices", {})
    monkeypatch.setattr(story_stream, "_device_stories", {})
    monkeypatch.setattr(story_stream, "_device_prefetches", {})

    async def fake_chunk(chunk_text, language, prompt_wav_path, is_last) -> bytes:
        # The first START_CHUNKS are quick: a play request waits for them.
        if chunk_text.startswith(("First", "Second")):
            return b"RIFF"
        await asyncio.sleep(30)  # stands in for a slow Colab chunk
        return b"RIFF"

    monkeypatch.setattr(story_stream, "generate_story_chunk_audio", fake_chunk)
    monkeypatch.setattr(story_stream, "chunk_story", lambda text: ["First chunk.", "Second chunk.", "Third chunk."])


def test_late_cancel_of_earlier_play_keeps_story_generating(tmp_path, monkeypatch) -> None:
    # A -> B -> A: the cancel of the first play of A must not stop the second one.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="a1")
        output = await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="a2")
        key = output["key"]
        worker = story_stream._workers[key]
        assert story_stream.cancel_story_play("a1") is False
        await asyncio.sleep(0.05)
        assert not worker.done()
        assert story_stream._workers[key] is worker
        # The last listener leaving stops it.
        assert story_stream.cancel_story_play("a2") is True
        await asyncio.gather(worker, return_exceptions=True)
        assert worker.cancelled()

    asyncio.run(scenario())


def test_cancel_while_preparing_drops_first_chunk(tmp_path, monkeypatch) -> None:
    # The listener skips a story before its first part is ready: the request answers "cancelled".
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        # Keep both GPUs busy with another story, so chunk 0 of this one is still queued.
        busy = ["Busy one.", "Busy two."]
        for index in range(2):
            story_stream._submit_chunk("other", index, busy, "English", "prompt.wav", story_stream.PRIO_FIRST)
        await asyncio.sleep(0.01)
        start = asyncio.create_task(
            story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="p1")
        )
        await asyncio.sleep(0.05)
        key = story_stream.story_cache_key("story", "v1", "English", "default")
        assert story_stream._plays == {"p1": key}
        story_stream.cancel_story_play("p1")
        output = await asyncio.wait_for(start, 1.0)
        assert output["cancelled"] is True
        assert story_stream.story_stream_error(key) is None

    asyncio.run(scenario())


def test_starting_a_story_drops_stale_prefetches(tmp_path, monkeypatch) -> None:
    # Neighbours prefetched for the previous story must not take a GPU ahead of the new one.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        # Keep both GPUs busy, so the prefetched chunks are still queued.
        busy = ["Busy one.", "Busy two."]
        for index in range(2):
            story_stream._submit_chunk("other", index, busy, "English", "prompt.wav", story_stream.PRIO_FIRST)
        await asyncio.sleep(0.01)
        stale = await story_stream.prefetch_story_start("stale story", "English", "v1", "default", "prompt.wav")
        kept = await story_stream.prefetch_story_start("next story", "English", "v1", "default", "prompt.wav")
        stale_futures = [story_stream._jobs[(stale, index)].future for index in range(story_stream.PREFETCH_CHUNKS)]
        start = asyncio.create_task(
            story_stream.start_story_stream("next story", "English", "v1", "default", "prompt.wav", play_id="p1")
        )
        await asyncio.sleep(0.05)
        assert all(future.cancelled() for future in stale_futures)
        assert not any(key[0] == stale for key in story_stream._jobs)
        # The story being started keeps its prefetched chunks.
        assert (kept, 0) in story_stream._jobs
        assert (kept, 1) in story_stream._jobs
        start.cancel()
        await asyncio.gather(start, return_exceptions=True)

    asyncio.run(scenario())


def _keep_gpus_busy() -> None:
    busy = ["Busy one.", "Busy two."]
    for index in range(2):
        story_stream._submit_chunk("other", index, busy, "English", "prompt.wav", story_stream.PRIO_FIRST)


def test_starting_a_story_keeps_other_devices_prefetches(tmp_path, monkeypatch) -> None:
    # Phone X starting a story must not drop the next story phone Y prefetched.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        _keep_gpus_busy()
        await asyncio.sleep(0.01)
        mine = await story_stream.prefetch_story_start("x next", "English", "v1", "default", "prompt.wav", device_id="X")
        theirs = await story_stream.prefetch_story_start("y next", "English", "v1", "default", "prompt.wav", device_id="Y")
        start = asyncio.create_task(
            story_stream.start_story_stream("x story", "English", "v1", "default", "prompt.wav", device_id="X")
        )
        await asyncio.sleep(0.05)
        assert not any(key[0] == mine for key in story_stream._jobs)
        assert (theirs, 0) in story_stream._jobs
        assert (theirs, 1) in story_stream._jobs
        start.cancel()
        await asyncio.gather(start, return_exceptions=True)

    asyncio.run(scenario())


def test_shared_prefetch_kept_while_another_device_needs_it(tmp_path, monkeypatch) -> None:
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        _keep_gpus_busy()
        await asyncio.sleep(0.01)
        shared = await story_stream.prefetch_story_start("shared", "English", "v1", "default", "prompt.wav", device_id="X")
        await story_stream.prefetch_story_start("shared", "English", "v1", "default", "prompt.wav", device_id="Y")
        start = asyncio.create_task(
            story_stream.start_story_stream("x story", "English", "v1", "default", "prompt.wav", device_id="X")
        )
        await asyncio.sleep(0.05)
        assert story_stream._jobs[(shared, 0)].prefetched_for == {"Y"}
        start.cancel()
        await asyncio.gather(start, return_exceptions=True)

    asyncio.run(scenario())


def test_device_prefetches_are_capped(tmp_path, monkeypatch) -> None:
    # One phone prefetching many stories keeps only the newest few in the queue.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        _keep_gpus_busy()
        await asyncio.sleep(0.01)
        keys = [
            await story_stream.prefetch_story_start(f"story {n}", "English", "v1", "default", "prompt.wav", device_id="X")
            for n in range(story_stream.PREFETCH_STORIES_PER_DEVICE + 2)
        ]
        queued = {key for key, _ in story_stream._jobs if key != "other"}
        assert queued == set(keys[-story_stream.PREFETCH_STORIES_PER_DEVICE:])

    asyncio.run(scenario())


def test_device_starting_another_story_stops_the_previous_one(tmp_path, monkeypatch) -> None:
    # The app's cancel never arrived: the server still lets one phone generate one story only.
    _fresh_scheduler(tmp_path, monkeypatch)
    monkeypatch.setattr(story_stream, "chunk_story", lambda text: ["First chunk.", "Second chunk.", "Third chunk."])

    async def scenario() -> None:
        first = await story_stream.start_story_stream(
            "story a", "English", "v1", "default", "prompt.wav", play_id="a1", device_id="X"
        )
        old = story_stream._workers[first["key"]]
        second = await story_stream.start_story_stream(
            "story b", "English", "v1", "default", "prompt.wav", play_id="b1", device_id="X"
        )
        await asyncio.gather(old, return_exceptions=True)
        assert old.cancelled()
        assert story_stream._plays == {"b1": second["key"]}
        assert story_stream._device_stories == {"X": second["key"]}
        story_stream._workers[second["key"]].cancel()
        await asyncio.gather(story_stream._workers[second["key"]], return_exceptions=True)

    asyncio.run(scenario())


def test_listener_leaving_during_merge_still_finishes_the_story(tmp_path, monkeypatch) -> None:
    # Every chunk is made and the merge is running when the listener leaves: the story must still
    # be finished (compressed, uploaded, marked ready), never marked partial.
    _fresh_scheduler(tmp_path, monkeypatch)
    monkeypatch.setattr(story_stream, "chunk_story", lambda text: ["First chunk.", "Second chunk."])
    monkeypatch.setattr(story_stream, "_finish_tasks", set())
    merging = asyncio.Event()
    release = threading.Event()
    loops: list[asyncio.AbstractEventLoop] = []
    finished: list[str] = []
    partial: list[str] = []

    def slow_merge(paths, dest):
        loops[0].call_soon_threadsafe(merging.set)
        release.wait(5)
        dest.write_bytes(b"RIFF")
        return dest

    async def fake_finish(story_key, final_path, chunk_count) -> None:
        finished.append(story_key)

    async def fake_partial(story_key) -> None:
        partial.append(story_key)

    monkeypatch.setattr(story_stream, "_merge_chunk_wavs", slow_merge)
    monkeypatch.setattr(story_stream, "_finish_story", fake_finish)
    monkeypatch.setattr(story_stream.story_audio_store, "mark_partial", fake_partial)

    async def scenario() -> None:
        loops.append(asyncio.get_running_loop())
        output = await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav")
        key = output["key"]
        worker = story_stream._workers[key]
        await asyncio.wait_for(merging.wait(), 5)
        # The listener leaves while final.wav is being written.
        story_stream.cancel_story_stream(key, include_first=True)
        await asyncio.gather(worker, return_exceptions=True)
        assert worker.cancelled()
        release.set()
        await asyncio.wait_for(asyncio.gather(*story_stream._finish_tasks), 5)
        assert finished == [key]
        assert partial == []
        assert story_stream.story_stream_final_path(key).exists()

    asyncio.run(scenario())


def test_story_another_device_listens_to_keeps_generating(tmp_path, monkeypatch) -> None:
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        shared = await story_stream.start_story_stream(
            "story a", "English", "v1", "default", "prompt.wav", play_id="x1", device_id="X"
        )
        await story_stream.start_story_stream("story a", "English", "v1", "default", "prompt.wav", play_id="y1", device_id="Y")
        worker = story_stream._workers[shared["key"]]
        other = await story_stream.start_story_stream(
            "story b", "English", "v1", "default", "prompt.wav", play_id="x2", device_id="X"
        )
        await asyncio.sleep(0.05)
        assert not worker.done()
        assert story_stream._plays == {"y1": shared["key"], "x2": other["key"]}
        workers = [story_stream._workers[key] for key in (shared["key"], other["key"])]
        for running in workers:
            running.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    asyncio.run(scenario())


def test_cancel_that_overtakes_its_start_request(tmp_path, monkeypatch) -> None:
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        assert story_stream.cancel_story_play("early") is False
        output = await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="early")
        assert output["cancelled"] is True
        assert output["key"] not in story_stream._workers

    asyncio.run(scenario())


def test_replay_right_after_cancel_starts_a_new_worker(tmp_path, monkeypatch) -> None:
    # A worker that was just cancelled is still finishing: a new play must not reuse it.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        output = await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="a1")
        key = output["key"]
        old = story_stream._workers[key]
        await asyncio.sleep(0.05)
        assert story_stream.cancel_story_play("a1") is True
        await story_stream.start_story_stream("story", "English", "v1", "default", "prompt.wav", play_id="a2")
        new = story_stream._workers[key]
        assert new is not old
        await asyncio.gather(old, return_exceptions=True)
        # The old worker finishing must not remove the new one.
        assert story_stream._workers.get(key) is new
        assert story_stream._plays == {"a2": key}
        new.cancel()
        await asyncio.gather(new, return_exceptions=True)

    asyncio.run(scenario())


def _running(story_key: str) -> list[int]:
    return sorted(index for (key, index), job in story_stream._jobs.items() if key == story_key and job.started)


def test_prefetch_takes_only_one_gpu(tmp_path, monkeypatch) -> None:
    # The next story is made on one GPU only; the other keeps making the playing story.
    _fresh_scheduler(tmp_path, monkeypatch)
    monkeypatch.setattr(story_stream, "chunk_story", lambda text: ["Slow one.", "Slow two.", "Slow three."])

    async def scenario() -> None:
        playing = ["Slow one.", "Slow two.", "Slow three."]
        for index in range(1, 3):
            story_stream._submit_chunk("playing", index, playing, "English", "prompt.wav", story_stream.PRIO_ACTIVE)
        nxt = await story_stream.prefetch_story_start("next story", "English", "v1", "default", "prompt.wav")
        await asyncio.sleep(0.05)
        assert _running(nxt) == [0]
        assert _running("playing") == [1]
        # Both GPUs are busy, so chunk 2 of the playing story and chunk 1 of the next one wait.
        assert not story_stream._jobs[("playing", 2)].started
        assert not story_stream._jobs[(nxt, 1)].started

    asyncio.run(scenario())


def test_prefetch_gpu_helps_playing_story_when_idle(tmp_path, monkeypatch) -> None:
    # With nothing to prefetch, both GPUs make the playing story.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        playing = ["Slow one.", "Slow two.", "Slow three."]
        for index in range(3):
            story_stream._submit_chunk("playing", index, playing, "English", "prompt.wav", story_stream.PRIO_ACTIVE)
        await asyncio.sleep(0.05)
        assert _running("playing") == [0, 1]

    asyncio.run(scenario())


def _queued(story_key: str, index: int = 1, priority: int = story_stream.PRIO_ACTIVE, started: bool = False):
    return story_stream._ChunkJob(
        story_key, index, "text", "English", "prompt.wav", False, priority, None, started=started
    )


def test_gpu_queue_full_counts_waiting_stories(monkeypatch) -> None:
    monkeypatch.setattr(story_stream, "MAX_WAITING_STORIES", 2)
    monkeypatch.setattr(story_stream, "_device_stories", {"phone": "mine"})
    jobs = {
        ("a", 1): _queued("a", 1),
        ("a", 2): _queued("a", 2),  # same story: counted once
        ("p", 0): _queued("p", 0, story_stream.PRIO_PREFETCH),  # prefetch: not counted
        ("g", 1): _queued("g", 1, started=True),  # on a GPU already: not waiting
    }
    monkeypatch.setattr(story_stream, "_jobs", jobs)
    assert not story_stream.gpu_queue_full("new")
    jobs[("b", 0)] = _queued("b", 0, story_stream.PRIO_FIRST)
    assert story_stream.gpu_queue_full("new")
    # A story already waiting always continues, and the phone's own story is about to be stopped.
    assert not story_stream.gpu_queue_full("a")
    jobs[("b", 0)] = _queued("mine", 0)
    assert not story_stream.gpu_queue_full("new", "phone")
    assert story_stream.gpu_queue_full("new", "other phone")
    monkeypatch.setattr(story_stream, "MAX_WAITING_STORIES", 0)
    assert not story_stream.gpu_queue_full("new")


def test_redis_failing_moves_the_queue_to_memory(tmp_path, monkeypatch, queue_backend) -> None:
    # Redis stops answering mid-run: queued chunks move to memory and are still made.
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        # Nothing listens on port 1: the first write to it fails.
        down = aioredis.from_url("redis://localhost:1/0", socket_connect_timeout=0.5)
        monkeypatch.setattr(
            story_stream, "_queue", gpu_queue.RedisQueue(down, TEST_PREFIX, on_fail=story_stream._queue_failed)
        )
        chunks = ["First chunk.", "Second chunk."]
        story_stream.story_stream_dir("k").mkdir(parents=True, exist_ok=True)
        futures = [
            story_stream._submit_chunk("k", index, chunks, "English", "prompt.wav", story_stream.PRIO_FIRST)
            for index in range(2)
        ]
        paths = await asyncio.wait_for(asyncio.gather(*futures), 5)
        assert [path.name for path in paths] == ["chunk_0.wav", "chunk_1.wav"]
        assert isinstance(story_stream._queue, gpu_queue.MemoryQueue)
        await down.aclose()

    asyncio.run(scenario())


def test_redis_queue_holds_the_waiting_chunks(tmp_path, monkeypatch, queue_backend) -> None:
    if queue_backend != "redis":
        pytest.skip("Redis only")
    _fresh_scheduler(tmp_path, monkeypatch)

    async def scenario() -> None:
        _keep_gpus_busy()
        playing = ["Slow one.", "Slow two.", "Slow three."]
        story_stream._submit_chunk("playing", 2, playing, "English", "prompt.wav", story_stream.PRIO_ACTIVE)
        await asyncio.sleep(0.1)
        client = aioredis.from_url(REDIS_URL, decode_responses=True)
        try:
            # Both GPUs are on "other": the playing story's chunk waits in Redis, with its data.
            assert await client.zrange(f"{TEST_PREFIX}:queue:{story_stream.PRIO_ACTIVE}", 0, -1) == ["playing:2"]
            data = await client.hgetall(f"{TEST_PREFIX}:job:playing:2")
            assert data["text"] == "Slow three." and data["state"] == "queued"
            assert (await client.hgetall(f"{TEST_PREFIX}:job:other:0"))["state"] == "started"
            # Cancelled: gone from Redis too.
            story_stream.cancel_story_stream("playing", include_first=True)
            await asyncio.sleep(0.1)
            assert await client.zrange(f"{TEST_PREFIX}:queue:{story_stream.PRIO_ACTIVE}", 0, -1) == []
            assert not await client.exists(f"{TEST_PREFIX}:job:playing:2")
        finally:
            await client.aclose()

    asyncio.run(scenario())
