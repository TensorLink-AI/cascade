"""Hippius storage backends — the registry (models) and S3 (logs/manifests).

cascade stores three kinds of artefact on Hippius:

* **Models / checkpoints / generators → the Hippius *registry* (Hippius Hub)** —
  the OCI model registry documented at https://docs.hippius.com/registry (the
  same backend teutonic uses, via ``hippius_hub``). An artefact lives in a Hub
  **repo** and is pinned by an immutable OCI manifest **digest** (``sha256:…``).
  It is referenced everywhere by ``repo@digest``: the digest *is* the content
  hash, so it both locates the artefact and doubles as the integrity digest —
  ``snapshot_download`` verifies the layer blobs against it on fetch. Miners
  commit ``metro-v1:gen:hippius:<repo>@<digest>``; the trainer publishes
  ``metro-v1:trained:hippius:<repo>@<digest>`` checkpoints.
* **Training manifests → Hippius S3** (a standard boto3 endpoint). Small JSON
  the validator polls; the trainer writes ``round-<id>.json`` and updates a
  ``latest.json`` pointer.
* **Training logs / metrics → Hippius S3.** Per-round, per-role JSONL emitted by
  the reference trainer (train loss, lr, throughput, eval-on-train metrics) for
  observability.

Both backends are behind **lazy imports** so the core package stays installable
without ``hippius-hub`` / ``boto3`` (unit tests, the miner's static path). The
``hippius_hub`` push/pull helpers are synchronous, so no event loop is needed.

Credentials are read from the environment, never from ``chain.toml`` (which is a
public, committed file):

* registry  — a Hub token (``HIPPIUS_HUB_TOKEN`` / ``HIPPIUS_TOKEN``) or a
  username/password pair (``HIPPIUS_HUB_USERNAME`` + ``HIPPIUS_HUB_PASSWORD``);
  ``HF_TOKEN`` for any ``hf:``-pinned artefact.
* S3        — ``HIPPIUS_S3_ACCESS_KEY`` / ``HIPPIUS_S3_SECRET_KEY``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


class StorageError(RuntimeError):
    """Any Hippius registry or S3 operation failed."""


class ObjectNotFound(StorageError):
    """A GET failed specifically because the OBJECT is absent (404 / NoSuchKey).

    Distinct from a plain :class:`StorageError` (auth, network, wrong
    bucket/region, a transient 5xx), which means "could not read" rather than
    "not there". Callers that treat an absent object as a normal empty state —
    e.g. a not-yet-published pool index — must catch THIS, never bare
    ``StorageError``, so a read failure surfaces loudly instead of masquerading
    as absence. Subclasses ``StorageError`` so existing ``except StorageError``
    handlers keep catching it."""


def _is_missing_object(exc: Exception) -> bool:
    """True when a boto GET failed because the object key is absent.

    Matches a missing OBJECT (``NoSuchKey`` / HTTP 404) only — a missing or
    inaccessible BUCKET (``NoSuchBucket``, ``403``, connection errors) is a
    read failure, not absence, and must NOT be reported as "not there".
    """
    resp = getattr(exc, "response", None)
    if not isinstance(resp, dict):
        return False
    code = str(resp.get("Error", {}).get("Code", ""))
    status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in {"NoSuchKey", "404"} or status == 404


# A Hippius Hub model reference is ``<repo>@<digest>``: a repo id plus an
# immutable OCI manifest digest. Two digest shapes are accepted — ``sha256:``
# (the canonical Hub OCI digest a push returns) and ``hf:`` (a vanilla
# HuggingFace commit SHA, for a genesis/eval artefact mirrored on HF without a
# Hub copy), mirroring teutonic's ``ModelRef``.
REPO_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._/-]*$")
DIGEST_RE = re.compile(r"^(sha256:[0-9a-f]{64}|hf:[0-9a-f]{40})$")


@dataclass(frozen=True)
class HubRef:
    """An immutable Hippius Hub reference: ``repo@digest``."""

    repo: str
    digest: str

    def __post_init__(self) -> None:
        repo = (self.repo or "").strip()
        digest = (self.digest or "").strip()
        if not REPO_RE.match(repo):
            raise StorageError(f"invalid Hippius Hub repo id: {self.repo!r}")
        if not DIGEST_RE.match(digest):
            raise StorageError(f"invalid Hippius Hub OCI digest: {self.digest!r}")
        object.__setattr__(self, "repo", repo)
        object.__setattr__(self, "digest", digest)

    @property
    def immutable_ref(self) -> str:
        return f"{self.repo}@{self.digest}"

    @classmethod
    def parse(cls, ref: str) -> HubRef:
        """Parse a ``repo@digest`` string; raise StorageError if malformed."""
        repo, sep, digest = (ref or "").strip().partition("@")
        if not sep:
            raise StorageError(f"not a Hippius Hub ref (expected repo@digest): {ref!r}")
        return cls(repo, digest)


def is_hub_ref(value: str) -> bool:
    """True if ``value`` parses as a ``repo@digest`` Hippius Hub reference."""
    try:
        HubRef.parse(value)
        return True
    except StorageError:
        return False


# ──────────────── deterministic tar (S3 eval-pool snapshots) ─────────────────
#
# Models/checkpoints/generators go to the Hub registry (above); these helpers
# pack the daily eval-pool snapshot into a reproducible tar stored on S3
# (``publish_pool_snapshot`` / ``fetch_pool_snapshot``), where the sha256 of the
# tar is the integrity check (S3 has no content-addressing of its own).


def pack_dir_to_tar(local_dir: Path | str) -> bytes:
    """Pack a directory into a reproducible (sorted, zeroed-metadata) tar blob.

    Two callers packing the same file tree get byte-identical tar bytes — so the
    snapshot's sha256 is stable across machines, which is what lets every
    validator verify it fetched the same eval-pool bytes (re-pack ⇒ same sha256).
    """
    d = Path(local_dir)
    if not d.is_dir():
        raise StorageError(f"not_a_directory: {d}")
    files = sorted(p for p in d.rglob("*") if p.is_file())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for p in files:
            arcname = p.relative_to(d).as_posix()
            info = tarfile.TarInfo(name=arcname)
            data = p.read_bytes()
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def unpack_tar_to_dir(tar_bytes: bytes, dest_dir: Path | str) -> Path:
    """Inverse of :func:`pack_dir_to_tar`; extracts safely under ``dest_dir``.

    Every member is vetted: only regular files and directories are allowed (no
    symlinks/hardlinks/devices), and every resolved path must stay strictly
    inside ``dest`` (a plain string-prefix check is unsafe — ``/dest`` prefixes
    the sibling ``/dest-evil``).
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise StorageError(f"unsafe_tar_member (link/dev): {member.name}")
            target = (dest / member.name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise StorageError(f"unsafe_tar_member (escapes dest): {member.name}")
        tar.extractall(dest)  # noqa: S202 — members vetted above
    return dest


def tar_cid_digest(tar_bytes: bytes) -> str:
    """sha256 of the packed tar — the integrity digest stored in the eval-pool
    snapshot index so a validator can verify the bytes it fetched from S3."""
    return hashlib.sha256(tar_bytes).hexdigest()


# ───────────────────────────── registry (Hippius Hub) ───────────────────────
#
# Models, checkpoints, and generators live on the Hippius Hub OCI registry
# (https://docs.hippius.com/registry — the same backend teutonic uses). A push
# returns an immutable ``sha256:`` manifest digest; ``repo@digest`` both locates
# and pins the artefact, so the digest doubles as the integrity hash (the fetch
# verifies layer blobs against it). Auth is read from the environment.

HUB_TOKEN_ENV_NAMES = ("HIPPIUS_HUB_TOKEN", "HIPPIUS_TOKEN", "CASCADE_HIPPIUS_TOKEN")
HUB_USERNAME_ENV_NAMES = ("HIPPIUS_HUB_USERNAME", "HIPPIUS_REGISTRY_USERNAME")
HUB_PASSWORD_ENV_NAMES = ("HIPPIUS_HUB_PASSWORD", "HIPPIUS_REGISTRY_PASSWORD")
HUB_TOKEN_PATH = Path("~/.cache/hippius/hub/token").expanduser()

# Files materialised from a fetched snapshot. Generators ship code + config +
# optional safetensors weights; checkpoints ship safetensors + config; eval
# pools ship .npy/.npz + metadata.json. Pickle weights are rejected later by
# cascade.interface.validation (loading them runs arbitrary code).
ALLOW_PATTERNS = [
    "*.py", "*.json", "*.txt", "*.md",
    "*.safetensors", "*.model", "tokenizer*", "special_tokens*",
    "*.npy", "*.npz",
]

# Never published, never fetched: the pyramid trainer's power-EMA comparison
# files (``pyramid_trainer.RAW_WEIGHTS_FILE`` / ``ema_weights_file``) are
# operator analysis data only. Excluded from every registry push so the
# published checkpoint is exactly the pre-shadow file set, and from every
# pull so a stray published copy never lands on a validator box (validators
# score ``weights.safetensors`` alone).
UNPUBLISHED_PATTERNS = ["weights_ema*.safetensors", "weights_raw.safetensors"]


def unpublished_file(name: str) -> bool:
    """True for a checkpoint file name that never goes to (or comes from) the
    registry — see :data:`UNPUBLISHED_PATTERNS`."""
    import fnmatch

    return any(fnmatch.fnmatchcase(str(name), p) for p in UNPUBLISHED_PATTERNS)


class HubAuthError(StorageError):
    """Hippius Hub auth is unavailable or clearly misconfigured."""


def _get_first_env(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return None


def _read_cached_hub_token() -> str | None:
    if HUB_TOKEN_PATH.exists():
        cached = HUB_TOKEN_PATH.read_text().strip()
        if cached:
            return cached
    return None


def _resolve_hub_token(action: str) -> str:
    """A Hub bearer token from an env token, the cached token, or a login.

    Raises :class:`HubAuthError` (a StorageError) if no usable credential is set,
    so a missing credential surfaces as a clear, non-retryable error.
    """
    token = _get_first_env(HUB_TOKEN_ENV_NAMES) or _read_cached_hub_token()
    if token:
        return token
    username = _get_first_env(HUB_USERNAME_ENV_NAMES)
    password = _get_first_env(HUB_PASSWORD_ENV_NAMES)
    if username and password:
        from hippius_hub import login as hub_login

        hub_login(username=username, password=password)
        cached = _read_cached_hub_token()
        if cached:
            return cached
    raise HubAuthError(
        f"{action} requires Hippius Hub auth: set a token "
        f"({', '.join(HUB_TOKEN_ENV_NAMES)}) or username+password "
        f"({HUB_USERNAME_ENV_NAMES[0]} + {HUB_PASSWORD_ENV_NAMES[0]})."
    )


def _resolve_hub_token_for_pull(action: str) -> str | bool:
    """Like :func:`_resolve_hub_token`, but pulls fall back to ANONYMOUS.

    The Hub token service grants anonymous pull tokens for public projects,
    and the cascade checkpoint/generator repos are public by design — they
    are the artefacts validators and auditors verify. A validator therefore
    needs no Hub account to eval a round — a strict resolver would raise
    HubAuthError on a pull the registry serves anonymously. Credentials, when
    present, are still used. Uploads keep the strict resolver — pushing
    always needs an identity. ``False`` is the library's explicit
    "anonymous; do not auto-discover" sentinel.
    """
    try:
        return _resolve_hub_token(action)
    except HubAuthError:
        import logging

        logging.getLogger("cascade.storage").info(
            "%s: no Hub credentials in env; using anonymous pull "
            "(public repos only)", action)
        return False


@dataclass(frozen=True)
class HubConfig:
    """How to reach the Hippius Hub OCI registry (credentials come from env).

    ``registry_url`` is informational — ``hippius_hub`` targets its own default
    endpoint and is not redirected by this value. ``namespace`` *is* used: it is
    the repo prefix the trainer/owner push under.
    """

    registry_url: str = "https://registry.hippius.com"
    namespace: str = "cascade"

    @classmethod
    def from_storage(cls, storage: object) -> HubConfig:
        """Build from a :class:`cascade.shared.config.StorageConfig`."""
        return cls(
            registry_url=getattr(storage, "hub_registry_url", "https://registry.hippius.com"),
            namespace=getattr(storage, "hub_namespace", "cascade"),
        )


@dataclass(frozen=True)
class HubUpload:
    ref: HubRef
    size_bytes: int


def _dir_size_bytes(local_dir: Path | str) -> int:
    return sum(p.stat().st_size for p in Path(local_dir).rglob("*")
               if p.is_file() and not unpublished_file(p.name))


# A Hub push/pull is one HTTP round-trip to an IPFS-backed OCI registry, so a
# single chunk can silently stall ("The read operation timed out") even when the
# operation would sail through on a fresh attempt — a miner's whole `cascade
# deploy` should not die on one flaky chunk after it already passed verify.
# Retry transient network failures with exponential backoff; a HubAuthError, an
# invalid ref, or a genuine "not found" is deterministic and surfaces at once.
HUB_MAX_ATTEMPTS = 4
HUB_BACKOFF_BASE_S = 2.0
# Checkpoint UPLOADS retry much longer than fetches: an upload sits at the end
# of a 3h training run, so waiting out a network flap is strictly cheaper than
# failing the entry (a ~10-min route flap outlives the fetch's 4×2s window
# and costs a full retrain). 8 × 5s doubling ≈ 10.6 min of patience
# before the HF mirror fallback (upload_dir_to_hub_or_hf) takes over.
UPLOAD_MAX_ATTEMPTS = 8
UPLOAD_BACKOFF_BASE_S = 5.0

# Substrings (lower-cased) that mark a Hub error as a transient network blip
# worth retrying. reqwest/requests timeouts surface as "read operation timed
# out" / "read timed out"; 5xx are the registry itself being briefly unhappy.
_RETRYABLE_HUB_ERROR_SUBSTRINGS = (
    "timed out", "timeout", "read operation",
    "connection reset", "connection aborted", "connection error",
    "broken pipe", "temporarily unavailable", "try again",
    " 500 ", " 502 ", " 503 ", " 504 ",
    "500 server error", "502 server error", "503 server error", "504 server error",
    # hippius_hub wraps mid-transfer disconnects as RuntimeError("chunk N
    # failed") whose cause chain reads "HTTP transport error / error decoding
    # response body / ... / end of file before message length reached".
    # Deliberately NOT matching "chunk ... failed" itself: the 401 variant
    # ("server returned 401 (Failed chunk bytes ...)") is an auth failure and
    # must stay non-retryable.
    "http transport error", "error decoding response body",
    "error reading a body", "end of file before message length reached",
    # Surfaces under "chunk 0 failed" on transient registry drops, where a
    # retry succeeds. A genuinely-local cause (disk
    # full) just burns the 3 extra attempts (~14s) before the same failure.
    "local i/o error",
    # hippius_core's client-side read-stall watchdog ("download read stalled:
    # no data for 30s" under "chunk N failed"): no bytes for N s on a live
    # connection — transient by definition, a fresh connection lands it.
    "read stalled", "no data for",
)


def _is_retryable_hub_error(exc: BaseException) -> bool:
    """True if ``exc`` looks like a transient network failure, not a permanent one.

    Auth failures (:class:`HubAuthError`) are deterministic and never retried.
    Timeouts and connection resets are — whether they arrive as a stdlib
    ``TimeoutError``/``ConnectionError`` or, more commonly, wrapped in a library
    HTTP error whose *message* carries the timeout text.
    """
    if isinstance(exc, HubAuthError):
        return False
    # Walk the cause chain: hippius_hub wraps transport failures as bare
    # RuntimeError("chunk N failed") / RuntimeError("local I/O error") with the
    # retryable detail ("http transport error", "error decoding response body",
    # ...) buried in __cause__/__context__. Matching only the top exception
    # classified those as permanent, so _retry_hub_op gave up after 1 of its 4
    # attempts on every transient chunk drop.
    # Auth stays non-retryable: a 401-wrapped chunk failure carries no
    # transport substring at any level of the chain.
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, (TimeoutError, ConnectionError)):
            return True
        text = f"{type(node).__name__}: {node}".lower()
        if any(sub in text for sub in _RETRYABLE_HUB_ERROR_SUBSTRINGS):
            return True
        node = node.__cause__ or node.__context__
    return False


# ─────────────── will this ref EVER fetch? (archiver's question) ─────────────
# `_is_retryable_hub_error` answers "should this call try again in two seconds?".
# A long-lived archiver needs the coarser question: is the upstream object still
# there at all? A miner may delete a Hub repo or flip it private at any moment,
# and the content-addressed digest we hold is then unfetchable *forever* — so a
# daily job that retries it every run burns network and, worse, fails every run
# on a condition no operator can act on.
FETCH_TRANSIENT = "transient"   # network blip / 5xx — retry, and stay loud
FETCH_GONE = "gone"             # 404 / deleted revision — no credential recovers it
FETCH_PRIVATE = "private"       # 401 / 403 — someone else's private repo

# Matched against the lower-cased "Type: message". These carry their own quoting
# or wording rather than a bare status number ON PURPOSE: HuggingFace error text
# embeds a hex request id, and a bare "403" cheerfully matches inside
# `Root=1-6a7810bf-202c13b5342efbca4385891c`.
_GONE_ERROR_SUBSTRINGS = (
    "not found in repository",      # hippius_hub: the revision was deleted
    "repository not found", "revision not found",
    "repositorynotfound", "revisionnotfound", "entrynotfound",
    "404 client error",             # huggingface_hub
    "'404 not found'",              # httpx: Client error '404 Not Found' for url '…'
)
_PRIVATE_ERROR_SUBSTRINGS = (
    "'401 unauthorized'", "'403 forbidden'",   # httpx, via hippius_hub
    "401 client error", "403 client error",    # huggingface_hub
    "gatedrepo", "is gated", "awaiting a review",
)


def classify_fetch_failure(exc: BaseException) -> str:
    """Coarse verdict on a failed Hub/HF fetch: is this ref worth retrying?

    Returns :data:`FETCH_GONE` (the upstream object no longer resolves),
    :data:`FETCH_PRIVATE` (it resolves, but not for the credentials we hold), or
    :data:`FETCH_TRANSIENT` for everything else. An unrecognised error is
    TRANSIENT deliberately: an archiver must keep retrying — and keep
    complaining about — a failure it does not understand.

    GONE means "unfetchable with the credentials we hold", not "provably
    deleted": HuggingFace answers 404 for a private repo the caller cannot see,
    so the two permanent verdicts differ only in which story upstream told. Both
    are permanent as far as the archive is concerned.
    """
    if isinstance(exc, HubAuthError):
        return FETCH_PRIVATE
    if _is_retryable_hub_error(exc):
        return FETCH_TRANSIENT
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(sub in text for sub in _PRIVATE_ERROR_SUBSTRINGS):
        return FETCH_PRIVATE
    if any(sub in text for sub in _GONE_ERROR_SUBSTRINGS):
        return FETCH_GONE
    return FETCH_TRANSIENT


def _retry_hub_op(op, what: str, *, attempts: int = HUB_MAX_ATTEMPTS,
                  base_delay: float = HUB_BACKOFF_BASE_S, sleep=time.sleep):
    """Run ``op`` (a Hub upload/download), retrying transient network failures.

    Backs off exponentially (``base_delay`` × 2ⁿ) between attempts. A
    non-retryable error (auth, bad ref) is re-raised immediately; exhausting the
    retries raises a :class:`StorageError` that names ``what`` and the last cause.
    """
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return op()
        except StorageError:
            raise  # our own validation errors (auth, bad digest) are deterministic
        except Exception as exc:  # noqa: BLE001 — classify below, re-raise if permanent
            last_exc = exc
            if attempt >= attempts or not _is_retryable_hub_error(exc):
                break
            sleep(base_delay * (2 ** (attempt - 1)))
    raise StorageError(f"{what} failed after {attempt} attempt(s): {last_exc}") from last_exc


# hippius_hub >= 0.6.0 writes every file >= 256 MiB as a "chunked-v2" object:
# a small JSON pointer layer (application/vnd.hippius.pointer.v2) plus untitled
# pack layers. The release pins hippius_hub 0.5.1 (uv.lock), which has no
# chunk support: its snapshot_download saves the POINTER as the file, so a
# chunked checkpoint is unverifiable on every validator that runs the
# release (2026-11-28: the lane B rebased candidate c2787703…, pushed from an
# eval pod whose venv resolved a newer hippius_hub — deploy/Dockerfile and pod
# venvs use `uv pip install -e`, not the lock). HIPPIUS_CHUNKED_WRITE=0 is
# hippius_hub's own switch back to the single-blob layout (0.5.1 ignores it:
# it only ever writes single blobs), so every cascade push stays readable by
# the pinned release. Set process-wide, not scoped: a scoped set/restore races
# between concurrent uploads, and cascade never wants a chunked write.
CHUNKED_WRITE_ENV = "HIPPIUS_CHUNKED_WRITE"


def force_single_blob_layout() -> None:
    """Make any hippius_hub push in this process use the single-blob layout."""
    os.environ[CHUNKED_WRITE_ENV] = "0"


def upload_dir_to_hub(local_dir: Path | str, repo: str, hub: HubConfig | None = None) -> HubUpload:
    """Upload a folder to a Hippius Hub ``repo`` and return its immutable ref.

    The push returns an OCI ``sha256:`` manifest digest; re-uploading identical
    content to the same repo yields the same digest — the audit hook for
    re-derived runs. ``hub`` is accepted for symmetry but the Hub endpoint is a
    package/server default; auth comes from the environment.
    """
    d = Path(local_dir)
    if not d.is_dir():
        raise StorageError(f"not_a_directory: {d}")
    try:
        from hippius_hub import upload_folder
    except ImportError as e:
        raise StorageError(
            "hippius-hub not installed; install the [hippius] extra to use the registry"
        ) from e
    token = _resolve_hub_token(f"Uploading {d} to {repo}")
    force_single_blob_layout()
    result = _retry_hub_op(
        lambda: upload_folder(
            repo_id=str(repo), folder_path=str(d), allow_patterns=ALLOW_PATTERNS,
            ignore_patterns=UNPUBLISHED_PATTERNS, token=token,
        ),
        f"upload of {d} to {repo}",
        attempts=UPLOAD_MAX_ATTEMPTS, base_delay=UPLOAD_BACKOFF_BASE_S,
    )
    digest = str(getattr(result, "oid", "") or "")
    if not DIGEST_RE.match(digest):
        raise StorageError(f"hub upload returned no usable sha256 digest: {result!r}")
    return HubUpload(ref=HubRef(str(repo), digest), size_bytes=_dir_size_bytes(d))


def upload_dir_to_hf(local_dir: Path | str, repo: str, *, token: str | None = None,
                     private: bool = False, endpoint: str | None = None) -> HubUpload:
    """Mirror a generator folder to a HuggingFace **model** repo and return its
    immutable ``repo@hf:<commit_sha>`` ref — a miner's escape hatch for submitting
    when the Hippius Hub OCI registry is down.

    The whole downstream path already understands ``hf:`` refs: ``fetch_from_hub``
    snapshot-downloads that exact revision (also a **model** repo, no repo_type),
    and ``parse_commit`` accepts the ``hf:[0-9a-f]{40}`` digest grammar — so an
    HF-mirrored submission is trained and audited exactly like a Hub one. Only
    files matching :data:`ALLOW_PATTERNS` are pushed (the same allow-list the Hub
    path uses), so the fetched content matches byte-for-byte.

    Caveat vs the Hub: the Hub's ``sha256:`` OCI digest is a *content* hash
    (identical content ⇒ same digest, the audit re-derivation anchor), whereas an
    HF ``oid`` is a git commit SHA — it pins an immutable revision but is not
    content-addressed, so re-uploading identical content yields a *new* ref. It
    still locates + pins the submission, which is all the chain commit needs.
    Auth: ``HF_TOKEN`` / ``HUGGINGFACE_API_KEY``.

    ``private=True`` (trainer checkpoints, owner 2026-12-14) creates the repo
    private and makes an existing public one private; a miner's generator
    escape hatch keeps the default (public: the trainer must read it).
    ``endpoint`` points the same client at another huggingface_hub server
    (the Hippius Hub, :func:`upload_dir_to_hippius_hf`).
    """
    d = Path(local_dir)
    if not d.is_dir():
        raise StorageError(f"not_a_directory: {d}")
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise StorageError(
            "huggingface_hub not installed; install the [hippius] extra to mirror to HF"
        ) from e
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")
    if not tok:
        raise HubAuthError(
            f"mirroring {d} to HF repo {repo} requires an HF token: set HF_TOKEN "
            "(or HUGGINGFACE_API_KEY)."
        )
    api = HfApi(token=tok, endpoint=endpoint) if endpoint else HfApi(token=tok)
    with contextlib.suppress(Exception):  # may already exist / no create perm
        api.create_repo(str(repo), repo_type="model", private=private, exist_ok=True)
    if private:
        with contextlib.suppress(Exception):  # an existing repo created public
            api.update_repo_settings(str(repo), private=True, repo_type="model")
    info = api.upload_folder(
        repo_id=str(repo), folder_path=str(d), repo_type="model",
        allow_patterns=ALLOW_PATTERNS, ignore_patterns=UNPUBLISHED_PATTERNS,
        commit_message=f"cascade generator submission: {d.name}",
    )
    oid = str(getattr(info, "oid", "") or "")
    if not re.fullmatch(r"[0-9a-f]{40}", oid):
        # A short oid / tag won't satisfy DIGEST_RE — resolve main's full sha so
        # the ref pins an immutable revision the trainer can fetch.
        with contextlib.suppress(Exception):
            refs = api.list_repo_refs(str(repo), repo_type="model")
            oid = next((b.target_commit for b in refs.branches if b.name == "main"), oid)
    if not re.fullmatch(r"[0-9a-f]{40}", oid):
        raise StorageError(f"HF upload returned no usable commit sha: {info!r}")
    return HubUpload(ref=HubRef(str(repo), f"hf:{oid}"), size_bytes=_dir_size_bytes(d))


# The Hippius Hub stopped taking models over the OCI registry API (2026-12-11:
# "the registry API takes container images, not models ... Push models with
# huggingface_hub: set HF_ENDPOINT=https://hub.hippius.com and use a hip_ key").
# Checkpoints go there through huggingface_hub, PRIVATE, under the same repo
# names; the ref keeps the ``repo@hf:<commit>`` grammar every checker parses.
HIPPIUS_HF_TOKEN_ENV = "HIPPIUS_HF_TOKEN"
HIPPIUS_HF_ENDPOINT_ENV = "HIPPIUS_HF_ENDPOINT"
HIPPIUS_HF_ENDPOINT_DEFAULT = "https://hub.hippius.com"


def hippius_hf_endpoint() -> str:
    """``HIPPIUS_HF_ENDPOINT`` or the Hippius Hub. Never ``HF_ENDPOINT`` (real HF)."""
    return str(os.environ.get(HIPPIUS_HF_ENDPOINT_ENV) or HIPPIUS_HF_ENDPOINT_DEFAULT).rstrip("/")


def hippius_hf_token() -> str:
    """The Hippius Hub key (``hip_...``) or "" when this process holds none."""
    return str(os.environ.get(HIPPIUS_HF_TOKEN_ENV) or "").strip()


def upload_dir_to_hippius_hf(local_dir: Path | str, repo: str) -> HubUpload:
    """Push a folder to a PRIVATE Hippius Hub model repo via huggingface_hub and
    return its ``repo@hf:<commit_sha>`` ref (read back by :func:`fetch_from_hub`,
    which tries the Hippius Hub first for ``hf:`` refs)."""
    tok = hippius_hf_token()
    if not tok:
        raise HubAuthError(f"pushing {local_dir} to the Hippius Hub needs {HIPPIUS_HF_TOKEN_ENV}")
    return _retry_hub_op(
        lambda: upload_dir_to_hf(local_dir, repo, token=tok, private=True,
                                 endpoint=hippius_hf_endpoint()),
        f"Hippius Hub upload of {local_dir} to {repo}",
        attempts=UPLOAD_MAX_ATTEMPTS, base_delay=UPLOAD_BACKOFF_BASE_S,
    )


def upload_dir_to_hub_or_hf(
    local_dir: Path | str,
    repo: str,
    hub: HubConfig | None = None,
    *,
    hf_repo: str | None = None,
    hf_token: str | None = None,
) -> HubUpload:
    """Push a folder to the Hippius Hub, mirroring to a HuggingFace **model** repo
    when the Hub is unreachable — the training path's counterpart to the miner's
    ``cascade deploy --hf-repo`` escape hatch.

    The Hub is priority-one: its ``sha256:`` OCI digest is content-addressed and
    is the audit re-derivation anchor, so it is always tried first (with the usual
    retry/backoff in :func:`upload_dir_to_hub`). Only if that ultimately raises a
    :class:`StorageError` — a Hub outage, the ``_ensure_config_blob_uploaded``
    class of failure that otherwise aborts a round — *and* ``hf_repo`` is set do we
    fall back to :func:`upload_dir_to_hf` and return its ``repo@hf:<sha>`` ref,
    which the whole downstream (``fetch_from_hub``, ``parse_commit``) already
    handles. The trade: an ``hf:`` ref pins an immutable revision but is a git
    commit sha, not a content hash, so a fallback round stays auditable by
    corpus/contract digest but not by a re-derived checkpoint digest. With no
    ``hf_repo`` the Hub error propagates unchanged (the prior, Hub-only behaviour),
    so callers that must not silently mirror off-Hub are unaffected.
    """
    import logging

    log = logging.getLogger("cascade.storage")
    if hippius_hf_token():
        try:
            return upload_dir_to_hippius_hf(local_dir, repo)
        except StorageError as e:
            log.warning("Hippius Hub (huggingface_hub) upload of %s to %s failed (%s); "
                        "trying the OCI registry", local_dir, repo, e)
    try:
        return upload_dir_to_hub(local_dir, repo, hub)
    except StorageError as hub_exc:
        if not hf_repo:
            raise
        log.warning(
            "Hub upload of %s to %s failed (%s); mirroring to HuggingFace %s (private)",
            local_dir, repo, hub_exc, hf_repo,
        )
        return upload_dir_to_hf(local_dir, hf_repo, token=hf_token, private=True)


def _hf_not_there(exc: BaseException) -> bool:
    """A huggingface_hub fetch failed because the repo / revision is not on that
    server (or not visible to this key) — try the next server, never retry."""
    cause = exc.__cause__ or exc
    name = type(cause).__name__
    if name in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError",
                "EntryNotFoundError"):
        return True
    code = getattr(getattr(cause, "response", None), "status_code", None)
    return code in (401, 403, 404)


# Written into a snapshot dir as the LAST step before the atomic rename into
# place, so its presence proves the dir holds a complete verified snapshot.
FETCH_COMPLETE_MARKER = ".fetch_complete"


# ───────────── chunked-v2 objects: reassembled in cascade's code ─────────────
# Layout (hippius_hub >= 0.6.0, read from the 2026-11-28 object c2787703…):
#   manifest  annotations {"com.hippius.layout": "chunked-v2"},
#             artifactType application/vnd.hippius.chunked.v2
#   pointer   titled layer, mediaType application/vnd.hippius.pointer.v2,
#             annotations com.hippius.file.size / .file.digest / .chunk.count;
#             its blob is JSON {"chunks": [{"digest", "offset", "pack", "size"}…],
#             "file": {"digest", "size"}, "version": "chunked-v2"}
#   packs     untitled layers, mediaType application/vnd.hippius.pack.v1
# Chunks are listed in FILE order (file offset = sum of preceding sizes);
# "pack"/"offset" locate each chunk's bytes inside a pack blob; "digest" is
# sha256 of the chunk's bytes; file.digest is sha256 of the whole file.
# The pinned hippius_hub 0.5.1 skips the untitled packs and writes the pointer
# blob under the file's title, so fetch_from_hub detects such a file and
# rebuilds it here, verified end to end against the pinned manifest digest:
#   ref digest → manifest bytes → pointer layer digest → chunk + pack digests
#   → whole-file size + sha256.
CHUNKED_V2_VERSION = "chunked-v2"
CHUNKED_POINTER_MEDIA_TYPE = "application/vnd.hippius.pointer.v2"
CHUNKED_PACK_MEDIA_TYPE = "application/vnd.hippius.pack.v1"
_ANN_FILE_SIZE = "com.hippius.file.size"
_ANN_FILE_DIGEST = "com.hippius.file.digest"
_ANN_CHUNK_COUNT = "com.hippius.chunk.count"
_ANN_TITLE = "org.opencontainers.image.title"
# The c2787703… index is 196 KB for 4.9 GB (989 chunks, ~200 B each); 64 MiB
# covers >1 TB files. Anything larger is never read as a candidate index.
CHUNKED_INDEX_MAX_BYTES = 64 * 1024 * 1024
_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_IO_BLOCK = 4 * 1024 * 1024


@dataclass(frozen=True)
class ChunkRef:
    digest: str        # sha256 of this chunk's bytes
    size: int
    pack: str          # digest of the pack blob holding it
    pack_offset: int   # where in that pack


@dataclass(frozen=True)
class ChunkedIndex:
    file_digest: str
    file_size: int
    chunks: tuple[ChunkRef, ...]


def _layer_file_size(layer: dict) -> int:
    """Bytes a titled layer becomes on disk (a chunked pointer: its file)."""
    if layer.get("mediaType") == CHUNKED_POINTER_MEDIA_TYPE:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            return int(layer["annotations"][_ANN_FILE_SIZE])
    return int(layer.get("size", 0))


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_chunked_v2_index(data: bytes) -> ChunkedIndex | None:
    """``data`` as a chunked-v2 pointer blob, or None when it is not one.

    Exact schema: a JSON object with exactly ``chunks``/``file``/``version``,
    ``version == "chunked-v2"``. Anything else (a real file, a config.json)
    is None. A document that IS shaped as an index but violates the schema
    (bad digests, non-integer sizes, sizes not summing to ``file.size``)
    raises :class:`StorageError` — reassembling from it would be wrong."""
    head = data[:64].lstrip()
    if not head.startswith(b"{"):
        return None
    try:
        doc = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None
    if not (isinstance(doc, dict) and set(doc) == {"chunks", "file", "version"}
            and doc.get("version") == CHUNKED_V2_VERSION):
        return None
    f, chunks = doc["file"], doc["chunks"]
    bad = "chunked_v2_index_malformed"
    if not (isinstance(f, dict) and set(f) == {"digest", "size"}
            and isinstance(f["digest"], str) and _SHA256_RE.match(f["digest"])
            and _is_int(f["size"]) and f["size"] >= 0):
        raise StorageError(f"{bad}: bad file entry {f!r}")
    if not isinstance(chunks, list) or not chunks:
        raise StorageError(f"{bad}: no chunks")
    refs = []
    for i, c in enumerate(chunks):
        if not (isinstance(c, dict) and set(c) == {"digest", "offset", "pack", "size"}
                and all(isinstance(c[k], str) and _SHA256_RE.match(c[k])
                        for k in ("digest", "pack"))
                and _is_int(c["size"]) and c["size"] > 0
                and _is_int(c["offset"]) and c["offset"] >= 0):
            raise StorageError(f"{bad}: chunk {i} {c!r}")
        refs.append(ChunkRef(c["digest"], c["size"], c["pack"], c["offset"]))
    if sum(r.size for r in refs) != f["size"]:
        raise StorageError(f"{bad}: chunk sizes sum to {sum(r.size for r in refs)} "
                           f"!= file.size {f['size']}")
    return ChunkedIndex(f["digest"], f["size"], tuple(refs))


def _read_candidate_index(path: Path) -> tuple[bytes, ChunkedIndex] | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > CHUNKED_INDEX_MAX_BYTES:
            return None
        with path.open("rb") as fh:
            if not fh.read(64).lstrip().startswith(b"{"):
                return None
        data = path.read_bytes()
    except OSError:
        return None
    idx = parse_chunked_v2_index(data)
    return (data, idx) if idx is not None else None


def chunked_index_files(snap_dir: Path | str) -> list[str]:
    """Relative paths in ``snap_dir`` that hold a chunked-v2 index instead of
    the file (what hippius_hub 0.5.1 leaves for a chunked object)."""
    root = Path(snap_dir)
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.rglob("*")):
        if p.name == FETCH_COMPLETE_MARKER:
            continue
        try:
            if _read_candidate_index(p) is not None:
                out.append(p.relative_to(root).as_posix())
        except StorageError:
            out.append(p.relative_to(root).as_posix())  # malformed index: not a file
    return out


def snapshot_complete(snap_dir: Path | str) -> bool:
    """True when ``snap_dir`` holds a complete snapshot: the marker AND no
    file is a chunked-v2 index. A marker over an index (written by a fetch
    before this check existed) is INCOMPLETE, so the next fetch heals it."""
    d = Path(snap_dir)
    return (d / FETCH_COMPLETE_MARKER).is_file() and not chunked_index_files(d)


class _HubBlobReader:
    """Raw reads from the Hippius OCI registry for one repo (same registry,
    same auth as hippius_hub's snapshot_download: its own bearer token)."""

    def __init__(self, repo: str, action: str) -> None:
        from hippius_hub.auth import get_oci_bearer_token
        from hippius_hub.constants import OCI_MANIFEST_ACCEPT, resolve_registry
        from hippius_hub.file_download import _oci_repo_path

        self._registry = resolve_registry(None)
        self._oci_repo = _oci_repo_path(repo, None)
        self._accept = OCI_MANIFEST_ACCEPT
        self._token = get_oci_bearer_token(self._oci_repo, _resolve_hub_token_for_pull(action))

    def _headers(self, **extra) -> dict:
        return {"Authorization": f"Bearer {self._token}", **extra}

    def manifest_bytes(self, digest: str) -> bytes:
        import httpx

        resp = httpx.get(f"{self._registry}/v2/{self._oci_repo}/manifests/{digest}",
                         headers=self._headers(Accept=self._accept), timeout=60.0,
                         follow_redirects=True)
        resp.raise_for_status()
        return resp.content

    def blob_to(self, digest: str, fh) -> None:
        """Stream blob ``digest`` into the open binary file ``fh``."""
        import httpx

        with httpx.stream("GET", f"{self._registry}/v2/{self._oci_repo}/blobs/{digest}",
                          headers=self._headers(), follow_redirects=True,
                          timeout=httpx.Timeout(60.0, read=120.0)) as resp:
            resp.raise_for_status()
            for block in resp.iter_bytes(_IO_BLOCK):
                fh.write(block)


def _chunked_registry_reader(ref: HubRef) -> _HubBlobReader:
    """Seam for tests (a fake registry)."""
    return _HubBlobReader(ref.repo, f"Reassembling {ref.immutable_ref}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(_IO_BLOCK):
            h.update(block)
    return "sha256:" + h.hexdigest()


def _pointer_layers(manifest: dict) -> tuple[dict, dict]:
    pointers, packs = {}, {}
    for layer in manifest.get("layers", []) or []:
        mt = layer.get("mediaType")
        if mt == CHUNKED_POINTER_MEDIA_TYPE:
            title = (layer.get("annotations") or {}).get(_ANN_TITLE)
            if title:
                pointers[title] = layer
        elif mt == CHUNKED_PACK_MEDIA_TYPE:
            packs[str(layer.get("digest"))] = int(layer.get("size", -1))
    return pointers, packs


def _assemble_chunked_file(reader, target: Path, idx: ChunkedIndex, packs: dict,
                           what: str) -> None:
    """Rebuild ``target`` from its packs; verified, then atomically replaced."""
    out = target.parent / f".{target.name}.chunked-{uuid.uuid4().hex[:8]}"
    pack_tmp = target.parent / f".{target.name}.pack-{uuid.uuid4().hex[:8]}"
    by_pack: dict[str, list[tuple[ChunkRef, int]]] = {}
    pos = 0
    for c in idx.chunks:
        if c.pack not in packs:
            raise StorageError(f"chunked_v2_pack_not_in_manifest: {what}: {c.pack}")
        by_pack.setdefault(c.pack, []).append((c, pos))
        pos += c.size
    try:
        with out.open("wb") as dst:
            dst.truncate(idx.file_size)
            for pack, targets in by_pack.items():
                def _pull(pack=pack):
                    with pack_tmp.open("wb") as fh:
                        reader.blob_to(pack, fh)
                _retry_hub_op(_pull, f"pack {pack[:19]}… of {what}")
                if pack_tmp.stat().st_size != packs[pack] or _sha256_file(pack_tmp) != pack:
                    raise StorageError(f"chunked_v2_pack_digest_mismatch: {what}: {pack}")
                with pack_tmp.open("rb") as src:
                    for c, file_off in targets:
                        src.seek(c.pack_offset)
                        data = src.read(c.size)
                        if len(data) != c.size or \
                                "sha256:" + hashlib.sha256(data).hexdigest() != c.digest:
                            raise StorageError(
                                f"chunked_v2_chunk_digest_mismatch: {what}: {c.digest}")
                        dst.seek(file_off)
                        dst.write(data)
                pack_tmp.unlink()
            dst.flush()
            os.fsync(dst.fileno())
        if out.stat().st_size != idx.file_size:
            raise StorageError(f"chunked_v2_file_size_mismatch: {what}")
        if _sha256_file(out) != idx.file_digest:
            raise StorageError(f"chunked_v2_file_digest_mismatch: {what}: "
                               f"expected {idx.file_digest}")
        os.replace(out, target)
    finally:
        for p in (out, pack_tmp):
            with contextlib.suppress(OSError):
                p.unlink()


def reassemble_chunked_v2(ref: HubRef | str, snap_dir: Path | str) -> list[str]:
    """Replace every chunked-v2 index in ``snap_dir`` (a snapshot of ``ref``)
    with the file it describes. Returns the rebuilt relative paths ([] when
    there is nothing to do — no registry call is made then).

    Every step is bound to the pinned digest: the manifest's sha256 must be
    ``ref.digest``; each index must be the blob of the manifest's pointer layer
    with that title (digest + size/digest annotations); every pack and chunk
    digest and the whole file's size + sha256 must verify. Any mismatch raises
    :class:`StorageError` and leaves the index in place (never a marker)."""
    ref = ref if isinstance(ref, HubRef) else HubRef.parse(ref)
    root = Path(snap_dir)
    found: list[tuple[str, bytes, ChunkedIndex]] = []
    for rel in chunked_index_files(root):
        got = _read_candidate_index(root / rel)  # raises on a malformed index
        if got is not None:
            found.append((rel, *got))
    if not found:
        return []
    if not _SHA256_RE.match(ref.digest):
        raise StorageError(f"chunked_v2_unsupported_ref: {ref.immutable_ref}")
    reader = _chunked_registry_reader(ref)
    raw = _retry_hub_op(lambda: reader.manifest_bytes(ref.digest),
                        f"manifest of {ref.immutable_ref}")
    if "sha256:" + hashlib.sha256(raw).hexdigest() != ref.digest:
        raise StorageError(f"chunked_v2_manifest_digest_mismatch: {ref.immutable_ref}")
    pointers, packs = _pointer_layers(json.loads(raw))
    import logging

    log = logging.getLogger("cascade.storage")
    done = []
    for rel, data, idx in found:
        what = f"{ref.immutable_ref}/{rel}"
        layer = pointers.get(rel)
        if layer is None:
            raise StorageError(f"chunked_v2_no_pointer_layer: {what}")
        ann = layer.get("annotations") or {}
        if ("sha256:" + hashlib.sha256(data).hexdigest() != layer.get("digest")
                or int(layer.get("size", -1)) != len(data)):
            raise StorageError(f"chunked_v2_pointer_digest_mismatch: {what}")
        try:
            ann_ok = (int(ann[_ANN_FILE_SIZE]) == idx.file_size
                      and ann[_ANN_FILE_DIGEST] == idx.file_digest
                      and int(ann.get(_ANN_CHUNK_COUNT, len(idx.chunks))) == len(idx.chunks))
        except (KeyError, TypeError, ValueError):
            ann_ok = False
        if not ann_ok:
            raise StorageError(f"chunked_v2_pointer_annotation_mismatch: {what}")
        log.warning("%s is a chunked-v2 object (%d chunks, %d bytes): reassembling",
                    what, len(idx.chunks), idx.file_size)
        _assemble_chunked_file(reader, root / rel, idx, packs, what)
        done.append(rel)
    return done


def _fetch_patterns(allow_patterns, ignore_patterns) -> tuple[list[str], list[str]]:
    """The (allow, ignore) a fetch passes: :data:`ALLOW_PATTERNS` unless
    narrowed; :data:`UNPUBLISHED_PATTERNS` are ALWAYS ignored."""
    allow = list(ALLOW_PATTERNS if allow_patterns is None else allow_patterns)
    ignore = list(UNPUBLISHED_PATTERNS) + [p for p in (ignore_patterns or ())
                                           if p not in UNPUBLISHED_PATTERNS]
    return allow, ignore


def hub_snapshot_bytes(ref: HubRef | str, *, allow_patterns: list[str] | None = None,
                       ignore_patterns: list[str] | None = None) -> int | None:
    """Best effort: the bytes :func:`fetch_from_hub` would write for ``ref``
    with these patterns (sum of the OCI manifest's matching layer sizes).
    None when unknown (an ``hf:`` / vault ref, no ``hippius_hub``, any
    registry error) — the caller then uses its own estimate."""
    try:
        ref = ref if isinstance(ref, HubRef) else HubRef.parse(ref)
        if ref.digest.startswith("hf:") or ref.repo == "vault/direct":
            return None
        from hippius_hub._oci import fetch_manifest, iter_titled_layers
        from hippius_hub.auth import get_oci_bearer_token
        from hippius_hub.constants import resolve_registry
        from hippius_hub.file_download import _oci_repo_path
        from huggingface_hub.utils import filter_repo_objects

        allow, ignore = _fetch_patterns(allow_patterns, ignore_patterns)
        oci_repo = _oci_repo_path(ref.repo, None)
        token = get_oci_bearer_token(
            oci_repo, _resolve_hub_token_for_pull(f"Sizing {ref.immutable_ref}"))
        manifest = fetch_manifest(resolve_registry(None), oci_repo, ref.digest, token).manifest
        # A chunked-v2 pointer layer is ~200 KB; the file it reassembles to
        # is its com.hippius.file.size annotation (what lands on disk).
        sizes = dict((t, _layer_file_size(layer)) for t, layer in iter_titled_layers(manifest))
        keep = filter_repo_objects(items=list(sizes), allow_patterns=allow,
                                   ignore_patterns=ignore)
        return sum(sizes[t] for t in keep)
    except Exception:  # noqa: BLE001 — sizing is advisory, never fatal
        return None


def fetch_from_hub(ref: HubRef | str, dest_dir: Path | str, hub: HubConfig | None = None, *,
                   allow_patterns: list[str] | None = None,
                   ignore_patterns: list[str] | None = None) -> Path:
    """Download an immutable Hub (or ``hf:``) snapshot into ``dest_dir``.

    ``allow_patterns`` / ``ignore_patterns`` narrow the file set (default
    :data:`ALLOW_PATTERNS`; :data:`UNPUBLISHED_PATTERNS` are always ignored).
    The completion marker does not record the patterns: a caller that
    narrows them must give the partial snapshot its own ``dest_dir``.

    ``ref`` may be a :class:`HubRef` or a ``repo@digest`` string. The OCI digest
    pins the content, so no separate integrity check is needed on fetch — a Hub
    that served the wrong bytes for a digest would fail the layer verification.

    Concurrency-safe against sibling processes fetching the same digest into the
    same ``dest_dir`` (heat lanes on one pod all warm-start from one checkpoint):
    the download lands in a private temp dir that is renamed into place only once
    complete, and a dir already carrying :data:`FETCH_COMPLETE_MARKER` is reused
    as-is — the digest pins the bytes, so a completed snapshot never goes stale,
    and a sibling lane reading the same dir is never pulled out from under.
    """
    ref = ref if isinstance(ref, HubRef) else HubRef.parse(ref)
    allow, ignore = _fetch_patterns(allow_patterns, ignore_patterns)
    dest = Path(dest_dir)
    if snapshot_complete(dest):
        return dest
    if (dest / FETCH_COMPLETE_MARKER).exists():
        import logging

        # A marker over a chunked-v2 index (a pre-fix fetch): incomplete.
        logging.getLogger("cascade.storage").warning(
            "%s: cached snapshot holds a chunked-v2 index %s; refetching",
            ref.immutable_ref, chunked_index_files(dest))
    if ref.repo == "vault/direct":
        # Direct-to-gateway submission (DEC-CA-0036): the reserved vault
        # namespace never touches a registry — it resolves from the private
        # store / staged ZIP, or the published champion object. Lazy import:
        # funding depends on this module, not the other way round.
        from ..funding.store import fetch_vault_snapshot

        return fetch_vault_snapshot(ref, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.fetch-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        if ref.digest.startswith("hf:"):
            from huggingface_hub import snapshot_download as hf_snapshot_download

            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")
            got = False
            if hippius_hf_token():
                # a checkpoint pushed to the Hippius Hub (private, same grammar);
                # not there (404 / unknown revision) -> the real-HF mirror below
                try:
                    _retry_hub_op(
                        lambda: hf_snapshot_download(
                            repo_id=ref.repo, revision=ref.digest[3:], local_dir=str(tmp),
                            allow_patterns=allow, ignore_patterns=ignore,
                            token=hippius_hf_token(), endpoint=hippius_hf_endpoint(),
                        ),
                        f"Hippius Hub fetch of {ref.immutable_ref}",
                    )
                    got = True
                except StorageError as e:
                    if not _hf_not_there(e):
                        raise
                    shutil.rmtree(tmp, ignore_errors=True)
            if not got:
                _retry_hub_op(
                    lambda: hf_snapshot_download(
                        repo_id=ref.repo, revision=ref.digest[3:], local_dir=str(tmp),
                        allow_patterns=allow, ignore_patterns=ignore,
                        token=hf_token,
                    ),
                    f"fetch of {ref.immutable_ref}",
                )
        else:
            try:
                from hippius_hub import snapshot_download
            except ImportError as e:
                raise StorageError(
                    "hippius-hub not installed; install the [hippius] extra to use the registry"
                ) from e
            hub_token = _resolve_hub_token_for_pull(f"Downloading {ref.immutable_ref}")
            try:
                _retry_hub_op(
                    lambda: snapshot_download(
                        repo_id=ref.repo, revision=ref.digest, local_dir=str(tmp),
                        allow_patterns=allow, ignore_patterns=ignore,
                        token=hub_token,
                    ),
                    f"fetch of {ref.immutable_ref}",
                )
            except Exception as e:
                denied = any(s in str(e).lower()
                             for s in ("401", "403", "unauthorized", "forbidden"))
                if hub_token is False and denied:
                    raise HubAuthError(
                        f"Anonymous pull of {ref.immutable_ref} was refused (private "
                        f"repo?): set a token ({', '.join(HUB_TOKEN_ENV_NAMES)}) or "
                        f"username+password ({HUB_USERNAME_ENV_NAMES[0]} + "
                        f"{HUB_PASSWORD_ENV_NAMES[0]})."
                    ) from e
                raise
            # hippius_hub 0.5.1 saves a chunked-v2 file's pointer as the file:
            # rebuild it (verified) BEFORE the marker, or the marker lies.
            reassemble_chunked_v2(ref, tmp)
        (tmp / FETCH_COMPLETE_MARKER).touch()
        try:
            os.rename(tmp, dest)
        except OSError:
            if snapshot_complete(dest):
                pass  # a sibling completed first — its snapshot is identical
            else:
                # dest holds a legacy or partial dir (no marker, or a marker
                # over a chunked-v2 index): replace it.
                shutil.rmtree(dest, ignore_errors=True)
                os.rename(tmp, dest)
        return dest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ─────────────────────────────────── S3 ─────────────────────────────────────


@dataclass(frozen=True)
class S3Config:
    """An S3-compatible endpoint + bucket. Credentials come from the environment
    (named by ``access_key_env`` / ``secret_key_env``, never stored here).

    Defaults target Hippius S3; the env-name fields let a second store (e.g. the
    eval-pool bucket on Cloudflare R2) read different credentials without
    touching the manifest store."""

    endpoint: str
    region: str
    bucket: str
    access_key_env: str = "HIPPIUS_S3_ACCESS_KEY"
    secret_key_env: str = "HIPPIUS_S3_SECRET_KEY"

    @classmethod
    def from_storage(cls, storage: object, *, bucket: str) -> S3Config:
        return cls(
            endpoint=getattr(storage, "s3_endpoint", "https://s3.hippius.com"),
            region=getattr(storage, "s3_region", "decentralized"),
            bucket=bucket,
        )


def _s3_client(s3cfg: S3Config):
    try:
        import boto3  # type: ignore
        from botocore.config import Config  # type: ignore
    except ImportError as e:
        raise StorageError(
            "boto3 not installed; install the [hippius] extra to use Hippius S3"
        ) from e
    access = os.environ.get(s3cfg.access_key_env)
    secret = os.environ.get(s3cfg.secret_key_env)
    if not access or not secret:
        raise StorageError(
            f"missing S3 credentials: set {s3cfg.access_key_env} / {s3cfg.secret_key_env}"
        )
    return boto3.client(
        "s3",
        endpoint_url=s3cfg.endpoint,
        region_name=s3cfg.region,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        # Tight deadlines: Hippius's gateway has slow nights, and every caller
        # here either has a fallback store (manifests) or retries on its own
        # poll cadence (pool index, provisioner watches). boto's defaults
        # (60s connect/read × legacy retries) let ONE bad GET burn minutes and
        # starve poll loops (heartbeat/trigger). read_timeout is
        # per-socket-read inactivity, not total transfer, so multi-MB objects
        # still stream fine as long as bytes flow.
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      connect_timeout=10, read_timeout=20,
                      retries={"max_attempts": 2, "mode": "standard"}),
    )


@dataclass
class S3Store:
    """Thin boto3 facade over one Hippius S3 bucket (lazy client)."""

    cfg: S3Config
    _client: object = None

    def client(self):
        if self._client is None:
            self._client = _s3_client(self.cfg)
        return self._client

    def _ensure_bucket(self) -> None:
        c = self.client()
        try:
            c.head_bucket(Bucket=self.cfg.bucket)
        except Exception:  # noqa: BLE001 — create if missing/inaccessible
            try:
                c.create_bucket(Bucket=self.cfg.bucket)
            except Exception as e:  # noqa: BLE001
                raise StorageError(f"bucket_unavailable: {self.cfg.bucket}: {e}") from e

    def put_bytes(
        self, key: str, data: bytes, *,
        content_type: str = "application/octet-stream", acl: str | None = None,
    ) -> None:
        """Write one object. ``acl`` sets a canned object ACL (e.g.
        ``"public-read"`` for the audit-facing receipts); None keeps the
        bucket default (private)."""
        self._ensure_bucket()
        kwargs = {"Bucket": self.cfg.bucket, "Key": key, "Body": data,
                  "ContentType": content_type}
        if acl:
            kwargs["ACL"] = acl
        try:
            self.client().put_object(**kwargs)
        except Exception as e:  # noqa: BLE001
            raise StorageError(f"s3_put_failed: {key}: {e}") from e

    def put_text(
        self, key: str, text: str, *,
        content_type: str = "text/plain", acl: str | None = None,
    ) -> None:
        self.put_bytes(key, text.encode("utf-8"), content_type=content_type, acl=acl)

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self.client().get_object(Bucket=self.cfg.bucket, Key=key)
            return resp["Body"].read()
        except Exception as e:  # noqa: BLE001
            if _is_missing_object(e):
                raise ObjectNotFound(f"s3_get_missing: {key}") from e
            raise StorageError(f"s3_get_failed: {key}: {e}") from e

    def get_text(self, key: str) -> str:
        return self.get_bytes(key).decode("utf-8")

    def get_bytes_mtime(self, key: str) -> tuple[bytes, float]:
        """``get_bytes`` plus the object's LastModified as a POSIX timestamp."""
        try:
            resp = self.client().get_object(Bucket=self.cfg.bucket, Key=key)
            return resp["Body"].read(), float(resp["LastModified"].timestamp())
        except Exception as e:  # noqa: BLE001
            if _is_missing_object(e):
                raise ObjectNotFound(f"s3_get_missing: {key}") from e
            raise StorageError(f"s3_get_failed: {key}: {e}") from e


def _hf_not_found(e: BaseException) -> bool:
    """True when a huggingface_hub read failed because the object/repo/revision
    does not exist (404), as opposed to auth/network/5xx."""
    try:
        from huggingface_hub.utils import (
            EntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except Exception:  # noqa: BLE001 — hub lib absent: cannot classify
        return False
    if isinstance(e, (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)):
        return True
    return getattr(getattr(e, "response", None), "status_code", None) == 404


@dataclass
class HFFallbackStore:
    """Hippius S3 primary + a HuggingFace-Hub dataset fallback that engages ONLY
    when S3 is unavailable.

    Hippius S3 has had degraded windows that 500 the manifest/receipt objects and
    stall the whole round loop. This wrapper keeps the loop running through such
    an outage without changing the happy path:

    * **reads** try S3 first, then the HF mirror;
    * **writes** go to S3 first and, only if S3 fails, land on HF so the object is
      not lost.

    So when Hippius is healthy there is **zero HF traffic** (no commit spam, no
    latency), and during a Hippius outage the trainer's manifest write and the
    validator's read (and receipt publish) both transparently ride the HF mirror
    — the round completes end-to-end. Duck-types :class:`S3Store` (same
    ``put_text``/``get_text``/``put_bytes``/``get_bytes``), so it drops into every
    manifest/receipt call site. Uses a HF **dataset** repo (``hf_backup_repo``);
    make it public so receipts stay auditable during an outage. Auth: ``HF_TOKEN``.
    """

    primary: S3Store
    hf_repo: str
    _api: object = None
    _ensured: bool = False
    # Keys this process wrote to HF because S3 refused the put. S3 may still
    # hold an OLDER copy of such a key (S3 refusing writes, not reads — the
    # 2026-12-09 "storage quota or payment required" outage), so these read
    # HF first; a later successful S3 put drops the key again.
    _hf_newer: set = field(default_factory=set)
    # Set while S3 refuses puts (cleared by a successful one). While set, a
    # key read from S3 is compared with its HF copy and the NEWER one wins:
    # a restarted process, or another process (trainer -> validator), never
    # wrote the key itself, yet S3 still holds a pre-outage copy (2026-12-09:
    # S3 lane-d/receipts/latest.json stuck at 9679500 while 9680400..9681300
    # landed on HF only).
    # Process-wide (class attribute, see ``_set_degraded``): every call site
    # opens its own store, and S3 refusing writes is an account condition.
    _degraded = False

    def _token(self) -> str | None:
        return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY")

    def _hf(self):
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self._token())
            if not self._ensured:
                # may already exist / caller lacks create perm — the upload will
                # surface the real error if the repo is genuinely unusable.
                with contextlib.suppress(Exception):
                    self._api.create_repo(self.hf_repo, repo_type="dataset",
                                          private=False, exist_ok=True)
                self._ensured = True
        return self._api

    def _hf_put(self, key: str, data: bytes) -> None:
        import io

        self._hf().upload_file(
            path_or_fileobj=io.BytesIO(data), path_in_repo=key,
            repo_id=self.hf_repo, repo_type="dataset",
            commit_message=f"cascade S3-fallback: {key}",
        )

    def _hf_get(self, key: str) -> bytes:
        from huggingface_hub import hf_hub_download

        # force_download: latest.json changes every round, so never serve a
        # cached (stale) revision from a prior fetch.
        path = hf_hub_download(
            repo_id=self.hf_repo, filename=key, repo_type="dataset",
            force_download=True, token=self._token(),
        )
        return Path(path).read_bytes()

    def put_bytes(self, key: str, data: bytes, *,
                  content_type: str = "application/octet-stream", acl: str | None = None) -> None:
        try:
            self.primary.put_bytes(key, data, content_type=content_type, acl=acl)
            self._hf_newer.discard(key)
            HFFallbackStore._degraded = False
            return
        except StorageError as e:
            import logging
            logging.getLogger("cascade.storage").warning(
                "S3 put failed for %s (%s); writing HF fallback %s", key, e, self.hf_repo)
        try:
            self._hf_put(key, data)
        except Exception as e:  # noqa: BLE001
            raise StorageError(f"both S3 and HF put failed for {key}: {e}") from e
        self._hf_newer.add(key)
        HFFallbackStore._degraded = True

    def put_text(self, key: str, text: str, *,
                 content_type: str = "text/plain", acl: str | None = None) -> None:
        self.put_bytes(key, text.encode("utf-8"), content_type=content_type, acl=acl)

    def get_bytes(self, key: str) -> bytes:
        if key in self._hf_newer:
            # The S3 copy (if any) predates the HF write: reading S3 first
            # would serve the stale object (lane D re-published 9681300 forty
            # times against an old S3 latest receipt, 2026-12-09).
            try:
                return self._hf_get(key)
            except Exception as e:  # noqa: BLE001 — fall through to S3
                import logging
                logging.getLogger("cascade.storage").warning(
                    "HF read failed for %s, newer than S3 (%s); reading S3", key, e)
        try:
            if self._degraded and hasattr(self.primary, "get_bytes_mtime"):
                data, s3_mtime = self.primary.get_bytes_mtime(key)
                return self._newer_of(key, data, s3_mtime)
            return self.primary.get_bytes(key)
        except StorageError as e:
            import logging
            logging.getLogger("cascade.storage").warning(
                "S3 get failed for %s (%s); reading HF fallback %s", key, e, self.hf_repo)
            primary_missing = isinstance(e, ObjectNotFound)
        try:
            data = self._hf_get(key)
        except Exception as e:  # noqa: BLE001
            if primary_missing and _hf_not_found(e):
                # Absent on BOTH layers is a verdict ("not published"), not an
                # outage — callers that treat ObjectNotFound as "absent" and
                # every other StorageError as "unreadable, retry" must see it
                # through the fallback layer too, or a read miss latches as
                # a permanent reject.
                raise ObjectNotFound(f"{key}: absent on S3 and HF fallback") from e
            raise StorageError(f"both S3 and HF get failed for {key}: {e}") from e
        if primary_missing:
            # HF holds an object S3 lacks: S3 is behind HF (writes landed on
            # HF only), so S3's other copies may be stale too.
            HFFallbackStore._degraded = True
        return data

    def get_text(self, key: str) -> str:
        return self.get_bytes(key).decode("utf-8")

    def _hf_mtime(self, key: str) -> float | None:
        """The HF copy's last-commit time, ``None`` when absent/unknown."""
        infos = self._hf().get_paths_info(self.hf_repo, [key], expand=True,
                                          repo_type="dataset")
        for info in infos:
            commit = getattr(info, "last_commit", None)
            date = getattr(commit, "date", None)
            if date is not None:
                return float(date.timestamp())
        return None

    def _newer_of(self, key: str, s3_data: bytes, s3_mtime: float) -> bytes:
        """While S3 refuses puts: the HF copy when it is newer than S3's."""
        import logging

        log = logging.getLogger("cascade.storage")
        try:
            hf_mtime = self._hf_mtime(key)
            if hf_mtime is None or hf_mtime <= s3_mtime:
                return s3_data
            data = self._hf_get(key)
        except Exception as e:  # noqa: BLE001 — HF unknown: S3 as before
            log.warning("HF newer-copy check failed for %s (%s); reading S3", key, e)
            return s3_data
        log.info("S3 copy of %s is older than HF's; reading HF %s", key, self.hf_repo)
        self._hf_newer.add(key)
        return data


@dataclass
class S3MirrorStore:
    """Hippius S3 primary + an S3-compatible (Cloudflare R2) mirror that receives
    a copy of every write — a genuine off-Hippius **backup**, not just a failover.

    Where :class:`HFFallbackStore` lands objects on HF *only while S3 is down* (so
    the mirror holds just the outage-era writes), this **dual-writes** every put to
    both stores, so the mirror always carries a complete, current copy of the
    manifest/receipt namespace. It therefore survives not only a Hippius S3
    *outage* but a Hippius S3 *data-loss* event — R2 keeps its own copy of every
    object that was ever written, healthy or not.

    * **writes** go to the primary first, then the mirror. A mirror-only failure
      is logged and swallowed — the object is safely on the primary, and a backup
      outage must never break the round loop. A primary failure still writes the
      mirror so the object is not lost (exactly like :class:`HFFallbackStore`);
      only if *both* fail does the put raise.
    * **reads** try the primary first, then fall back to the mirror.

    Duck-types :class:`S3Store` (``put_text``/``get_text``/``put_bytes``/
    ``get_bytes``), so it drops into every manifest/receipt call site through
    :func:`open_manifest_store`. The ``primary`` may itself be an
    :class:`HFFallbackStore`, so R2 and the HF failover can be stacked. R2 does
    not honour per-object canned ACLs, so a mirror write rejected for its ``acl``
    is retried without one — the backed-up bytes matter more than the ACL on the
    mirror copy (the primary keeps the public-read receipts).
    """

    primary: S3Store | HFFallbackStore
    mirror: S3Store

    @property
    def _mirror_label(self) -> str:
        return getattr(getattr(self.mirror, "cfg", None), "bucket", "r2-backup")

    def _mirror_put(self, key: str, data: bytes, *, content_type: str, acl: str | None) -> None:
        try:
            self.mirror.put_bytes(key, data, content_type=content_type, acl=acl)
        except StorageError:
            if not acl:
                raise
            # R2 rejects canned object ACLs — retry without so the backup lands.
            self.mirror.put_bytes(key, data, content_type=content_type)

    def put_bytes(self, key: str, data: bytes, *,
                  content_type: str = "application/octet-stream", acl: str | None = None) -> None:
        import logging
        log = logging.getLogger("cascade.storage")
        primary_ok = True
        try:
            self.primary.put_bytes(key, data, content_type=content_type, acl=acl)
        except StorageError as e:
            primary_ok = False
            log.warning("primary put failed for %s (%s); relying on R2 backup %s",
                        key, e, self._mirror_label)
        try:
            self._mirror_put(key, data, content_type=content_type, acl=acl)
        except Exception as e:  # noqa: BLE001 — a backup failure is not fatal on its own
            if not primary_ok:
                raise StorageError(f"both primary and R2 put failed for {key}: {e}") from e
            log.warning("R2 backup put failed for %s (%s); primary copy is intact",
                        key, e)

    def put_text(self, key: str, text: str, *,
                 content_type: str = "text/plain", acl: str | None = None) -> None:
        self.put_bytes(key, text.encode("utf-8"), content_type=content_type, acl=acl)

    def get_bytes(self, key: str) -> bytes:
        import logging
        log = logging.getLogger("cascade.storage")
        try:
            return self.primary.get_bytes(key)
        except ObjectNotFound as primary_absent:
            # The primary authoritatively reports the object absent. It MIGHT
            # still exist on the mirror (a primary data-loss event), so try the
            # mirror as a best-effort recovery. But the mirror is only that —
            # best-effort: if it too is absent OR is itself unreadable, trust the
            # primary's verdict and re-raise ObjectNotFound. This keeps callers
            # that treat absence as a normal empty state (e.g. read_pool_index's
            # not-yet-published bootstrap) working even while R2 is down, instead
            # of seeing a spurious read error that would reject every round.
            with contextlib.suppress(Exception):
                return self.mirror.get_bytes(key)
            raise primary_absent
        except StorageError as e:
            # A real primary read failure (5xx/auth/network), not absence: the
            # object's existence is unknown, so a mirror miss must stay a read
            # failure (never reported as definitive absence).
            log.warning("primary get failed for %s (%s); reading R2 backup %s",
                        key, e, self._mirror_label)
        try:
            return self.mirror.get_bytes(key)
        except Exception as e:  # noqa: BLE001
            raise StorageError(f"both primary and R2 get failed for {key}: {e}") from e

    def get_text(self, key: str) -> str:
        return self.get_bytes(key).decode("utf-8")


def backup_s3_store(storage: object, *, bucket: str) -> S3Store | None:
    """Build an :class:`S3Store` for the Cloudflare R2 (or any S3-compatible)
    backup of the manifest/receipt bucket, or ``None`` when no backup is configured.

    Enabled by ``[storage] backup_s3_endpoint`` (R2's
    ``https://<account>.r2.cloudflarestorage.com``); the mirror bucket defaults to
    ``[storage] backup_bucket`` and falls back to the same ``bucket`` name as the
    primary. ``backup_s3_region`` defaults to ``"auto"`` (R2's region). Credentials
    come from ``BACKUP_S3_ACCESS_KEY`` / ``BACKUP_S3_SECRET_KEY`` — a distinct pair
    from the Hippius keys, since the backup lives on a different provider.
    """
    endpoint = getattr(storage, "backup_s3_endpoint", "") or ""
    if not endpoint:
        return None
    region = getattr(storage, "backup_s3_region", "") or "auto"
    bkt = getattr(storage, "backup_bucket", "") or bucket
    cfg = S3Config(
        endpoint=endpoint,
        region=region,
        bucket=bkt,
        access_key_env="BACKUP_S3_ACCESS_KEY",
        secret_key_env="BACKUP_S3_SECRET_KEY",
    )
    return S3Store(cfg)


def open_manifest_store(storage: object) -> S3Store | HFFallbackStore | S3MirrorStore:
    """The manifest/receipt bucket store, with optional backups layered on.

    Base is a plain :class:`S3Store`; if ``[storage] hf_backup_repo`` is set it is
    wrapped in an :class:`HFFallbackStore` (HF failover, unchanged), and if
    ``[storage] backup_s3_endpoint`` is set the result is wrapped in an
    :class:`S3MirrorStore` that dual-writes every object to a Cloudflare R2 backup.
    With neither configured this is exactly a :class:`S3Store` — no behaviour
    change. Every manifest/receipt call site builds its store through here."""
    bucket = getattr(storage, "manifest_bucket", "cascade-manifests")
    s3 = S3Store(S3Config.from_storage(storage, bucket=bucket))
    repo = getattr(storage, "hf_backup_repo", "") or ""
    base: S3Store | HFFallbackStore = HFFallbackStore(s3, repo) if repo else s3
    mirror = backup_s3_store(storage, bucket=bucket)
    return S3MirrorStore(base, mirror) if mirror else base


# ───────────────────────── manifests + logs over S3 ─────────────────────────

MANIFEST_LATEST_KEY = "manifests/latest.json"

# Audit archive of miner generator code: miners routinely delete their repos
# post-round, which breaks anneals and audit replays. The round's own resolve-time fetch is
# the one guaranteed moment the code exists, so the trainer tars each fetched
# tree here, keyed by its commit reference (which pins the content digest).
# Immutable + tiny (code-only, max_repo_mb-bounded); R2 dual-write rides the
# mirror store like every other manifest-bucket put.
GENERATOR_ARCHIVE_PREFIX = "generators/"


def generator_archive_key(ref: str) -> str:
    """Bucket key of a generator ref's audit archive.

    The ref (``repo@sha256:<hex>`` or ``repo@hf:<rev>``) already pins content,
    so a filesystem-safe transliteration of it is content-addressed enough —
    and keeps the key greppable back to the manifest's ``gen_ref``."""
    safe = ref.strip().replace("/", "--").replace("@", "--").replace(":", "-")
    return f"{GENERATOR_ARCHIVE_PREFIX}{safe[:200]}.tar"


# Private (``vault/direct``) submissions archive to the operator-only
# king-archive bucket under this prefix — never to the shared manifest bucket.
PRIVATE_ARCHIVE_PREFIX = "vault/"


def private_archive_key(digest_hex: str) -> str:
    """King-archive key of a private submission's resolve-time tree tar,
    content-addressed by the vault digest."""
    return f"{PRIVATE_ARCHIVE_PREFIX}{digest_hex.strip().lower()}.tar"


def publish_public_json(store: object, key: str, doc: dict) -> str:
    """Write ``doc`` public-read at ``key``, retried private on a backend that
    rejects canned object ACLs (mirrors the receipt-index publish). Returns the
    key. For the unsigned, presentational docs (``status/chain.json``, the
    funded roster) — never for anything a verdict depends on."""
    text = json.dumps(doc, indent=2, sort_keys=True)
    try:
        store.put_text(key, text, content_type="application/json", acl="public-read")
    except StorageError:
        store.put_text(key, text, content_type="application/json")
    return key


def manifest_round_key(round_id: str) -> str:
    return f"manifests/round-{round_id}.json"


def publish_manifest(store: S3Store, manifest_text: str, round_id: str) -> str:
    """Write the round manifest and update the ``latest.json`` pointer.

    Returns the per-round key. Validators read :data:`MANIFEST_LATEST_KEY`.
    """
    key = manifest_round_key(round_id)
    store.put_text(key, manifest_text, content_type="application/json")
    store.put_text(MANIFEST_LATEST_KEY, manifest_text, content_type="application/json")
    return key


def read_latest_manifest(store: S3Store) -> str:
    """Read the current manifest JSON from ``latest.json``."""
    return store.get_text(MANIFEST_LATEST_KEY)


RECEIPT_LATEST_KEY = "receipts/latest.json"


def receipt_latest_key(validator_hotkey: str = "") -> str:
    """The validator's own latest-receipt pointer; the shared legacy key when
    no hotkey is given."""
    if validator_hotkey:
        return f"receipts/{validator_hotkey}/latest.json"
    return RECEIPT_LATEST_KEY


def receipt_round_key(round_id: str, validator_hotkey: str = "") -> str:
    """Per-round receipt key, namespaced per validator.

    With a hotkey the key is ``receipts/<hotkey>/round-<id>.json`` — every
    validator owns its own prefix, so any number of validators can publish
    receipts for the same round without overwriting each other. The bare
    form is the legacy single-writer layout, kept so old rounds stay
    readable and local/test paths without a wallet still work.
    """
    if validator_hotkey:
        return f"receipts/{validator_hotkey}/round-{round_id}.json"
    return f"receipts/round-{round_id}.json"


def publish_receipt(
    store: S3Store, receipt_text: str, round_id: str, *, validator_hotkey: str = ""
) -> str:
    """Write the round receipt under the validator's own prefix.

    Mirrors :func:`publish_manifest` — the validator publishes its signed
    :class:`cascade.shared.receipt.RoundReceipt` here after weights are set.
    Three objects are written: the validator's per-round receipt and
    ``latest.json`` (both under ``receipts/<hotkey>/`` — single-writer keys,
    so concurrent validators never clobber each other's audit trail), plus
    the shared :data:`RECEIPT_LATEST_KEY` convenience pointer. That shared
    pointer is last-writer-wins by design: honest validators agree on the
    verdict, and each validator's authoritative copy lives under its own
    prefix regardless. Returns the per-round key.

    Exception: a REJECTED receipt for a round whose round key already holds a
    SCORED one publishes nothing (see the guard below) — such a same-round
    downgrade is a restarted validator re-gating an old manifest, and letting
    it take the latest pointers blanked the public dashboard until the next
    scored round.

    Receipts are the audit-facing artefact, so each object is written with a
    ``public-read`` ACL: third parties can then GET it (and run
    ``cascade-audit``) with zero credentials while the bucket — manifests,
    logs — stays private. On a backend that rejects object ACLs the write is
    retried private (the audit's anonymous fetch then falls back to
    credentials, as documented in docs/AUDIT.md).
    """
    round_key = receipt_round_key(round_id, validator_hotkey)
    keys = [round_key, receipt_latest_key(validator_hotkey)]
    if validator_hotkey:
        keys.append(RECEIPT_LATEST_KEY)
    # A SCORED verdict is only ever superseded by another scored verdict: on a
    # same-round-id re-judgement that ends in a gate rejection, the rejected
    # receipt must not clobber the signed scored record at the round key
    # (e.g. a restart re-gating an old manifest after a contract switch). The
    # rejection stays visible via the latest
    # pointers; the round key keeps the authoritative scored copy.
    if _receipt_status(receipt_text) == "rejected" and _scored_receipt_at(store, round_key):
        import logging

        logging.getLogger("cascade.storage").warning(
            "suppressing rejected receipt for round %s: a scored receipt already "
            "sits at %s. A same-round scored→rejected re-judgement is a restart "
            "re-gating an old manifest (king_resyncing), not a new verdict — "
            "publishing it blanked the public dashboard's king/verdict for days "
            "(2026-07-21). Round key AND latest pointers keep the scored copy; "
            "the rejection stays diagnosable here and in the journal.",
            round_id, round_key)
        return round_key
    # Shared-pointer variant of the same protection: a validator that never
    # scored this round (nothing at its own round key — e.g. it rejected at a
    # gate) must still not steal the last-writer-wins shared pointer from
    # another validator's scored verdict of the SAME round. Its own prefix
    # keeps the rejection (that trail is the operator's diagnostic surface).
    if (_receipt_status(receipt_text) == "rejected" and RECEIPT_LATEST_KEY in keys
            and _scored_same_round_at(store, RECEIPT_LATEST_KEY, round_id)):
        import logging

        logging.getLogger("cascade.storage").warning(
            "keeping shared %s on the scored round-%s receipt; this rejected "
            "receipt publishes only under the validator's own prefix",
            RECEIPT_LATEST_KEY, round_id)
        keys.remove(RECEIPT_LATEST_KEY)
    try:
        for key in keys:
            store.put_text(key, receipt_text, content_type="application/json",
                           acl="public-read")
    except StorageError:
        # ACL unsupported on this backend: publish private rather than not at all.
        for key in keys:
            store.put_text(key, receipt_text, content_type="application/json")
    return round_key


def _receipt_status(receipt_text: str) -> str:
    try:
        doc = json.loads(receipt_text)
        return str(doc.get("status", "")) if isinstance(doc, dict) else ""
    except (ValueError, TypeError):
        return ""


def _scored_receipt_at(store: S3Store, key: str) -> bool:
    """Whether a receipt with ``status == "scored"`` already sits at ``key``.
    Unreadable/absent/malformed all read as False — precedence is best-effort,
    never a reason to fail a publish."""
    try:
        return _receipt_status(store.get_text(key)) == "scored"
    except Exception:  # noqa: BLE001 — absent key or store hiccup
        return False


def _scored_same_round_at(store: S3Store, key: str, round_id: str) -> bool:
    """Whether ``key`` holds a SCORED receipt for exactly ``round_id``.
    A scored receipt for a DIFFERENT round reads False: a newer round's
    rejection is real information and may move the pointer."""
    try:
        doc = json.loads(store.get_text(key))
        return (isinstance(doc, dict) and str(doc.get("status")) == "scored"
                and str(doc.get("round_id")) == str(round_id))
    except Exception:  # noqa: BLE001 — absent key or store hiccup
        return False


def read_receipt(store: S3Store, round_id: str, validator_hotkey: str = "") -> str:
    """Read one round's receipt JSON by round id (a validator's, or legacy)."""
    return store.get_text(receipt_round_key(round_id, validator_hotkey))


# ── receipts index (dashboard-facing) ───────────────────────────────────────
#
# The per-round receipts are the audit source of truth, but a static dashboard
# can't *list* a bucket to discover them. So every validator also maintains one
# shared public-read ``receipts/index.json`` — a rolling window of compact
# per-round summaries (see :func:`cascade.shared.receipt.summarize_receipt`) with
# a ``receipt_key`` pointer back to each signed receipt. Entries are keyed by
# ``(round_id, validator_hotkey)`` so a validator's update preserves its peers'
# entries; the read-modify-write itself is uncoordinated, so two validators
# publishing in the same instant can still drop one entry until that
# validator's next round. Acceptable because the index is presentational only:
# nothing here is signed or part of the audit contract (the per-validator
# receipts above are single-writer), and a stale/absent index never affects
# weights (the update is best-effort, like receipt publication).

RECEIPT_INDEX_KEY = "receipts/index.json"
RECEIPT_INDEX_SCHEMA = 2  # 2: entries keyed by (round_id, validator_hotkey)
RECEIPT_INDEX_MAX_KEEP = 400


def read_receipt_index(store: S3Store) -> dict:
    """Read ``receipts/index.json``; return an empty index if absent/malformed."""
    empty = {"schema": RECEIPT_INDEX_SCHEMA, "rounds": []}
    try:
        text = store.get_text(RECEIPT_INDEX_KEY)
    except StorageError:
        return empty
    try:
        doc = json.loads(text)
    except (ValueError, TypeError):
        return empty
    if not isinstance(doc, dict) or not isinstance(doc.get("rounds"), list):
        return empty
    return doc


def update_receipt_index(
    store: S3Store,
    summary: dict,
    *,
    updated_at: str = "",
    subnet: dict | None = None,
    chain: dict | None = None,
    max_keep: int = RECEIPT_INDEX_MAX_KEEP,
) -> dict:
    """Append/replace one entry in ``receipts/index.json`` and write it public-read.

    Idempotent per ``(round_id, validator_hotkey)`` — a re-published round
    replaces the same validator's entry and leaves other validators' entries
    for that round intact. Sorted by ``epoch_start_block`` then ``round_id``
    then ``validator_hotkey`` (chronological — round ids are block-hash seeds,
    not monotonic), and capped at ``max_keep`` most-recent entries.
    ``updated_at`` (an ISO stamp), ``subnet`` (``{"netuid", "name"}``),
    and ``chain`` (schedule anchor for the next-round countdown:
    ``{as_of, current_block, epoch_start_block, epoch_blocks, block_time_s}``)
    are optional header fields the dashboard shows. Returns the stored entry.
    """
    entry = dict(summary)
    hotkey = str(entry.get("validator_hotkey") or "")
    entry["receipt_key"] = receipt_round_key(str(entry.get("round_id", "")), hotkey)
    if updated_at:
        entry["published_at"] = updated_at

    doc = read_receipt_index(store)
    rid = str(entry.get("round_id"))
    prior = [r for r in doc.get("rounds", [])
             if (str(r.get("round_id")), str(r.get("validator_hotkey") or ""))
             == (rid, hotkey)]
    rounds = [r for r in doc.get("rounds", [])
              if (str(r.get("round_id")), str(r.get("validator_hotkey") or ""))
              != (rid, hotkey)]
    # Scored precedence (mirrors publish_receipt): a rejected re-judgement of
    # the same round must not erase this validator's scored entry (it would
    # blank the dashboard's king). The rejected receipt
    # remains reachable via receipts/<hotkey>/latest.json.
    if (str(entry.get("status")) == "rejected"
            and any(str(r.get("status")) == "scored" for r in prior)):
        entry = next(r for r in prior if str(r.get("status")) == "scored")
    rounds.append(entry)
    rounds.sort(key=lambda r: (int(r.get("epoch_start_block", 0)),
                               str(r.get("round_id", "")),
                               str(r.get("validator_hotkey") or "")))
    rounds = rounds[-max_keep:]

    out: dict = {"schema": RECEIPT_INDEX_SCHEMA, "rounds": rounds}
    if updated_at:
        out["updated_at"] = updated_at
    if subnet:
        out["subnet"] = subnet
    if chain:
        out["chain"] = chain

    text = json.dumps(out, indent=2, sort_keys=True)
    try:
        store.put_text(RECEIPT_INDEX_KEY, text, content_type="application/json", acl="public-read")
    except StorageError:
        # ACL unsupported on this backend: publish private rather than not at all.
        store.put_text(RECEIPT_INDEX_KEY, text, content_type="application/json")
    return entry


# ── static dashboard site ────────────────────────────────────────────────────
#
# The "notebook" — a single self-contained ``index.html`` — is served straight
# from the manifest bucket (public-read), reading the public receipts + index
# above. Mirrors teutonic, whose validator re-uploads its dashboard on restart.

WEBSITE_INDEX_KEY = "index.html"
# Second page, same bucket and same public receipts: a stakeholder-facing
# scoreboard (dethrones, improvement vs the launch baseline, scaling ladder,
# efficiency). Separate object so either page can be republished alone.
WEBSITE_STAKEHOLDERS_KEY = "stakeholders.html"


def publish_website(store: S3Store, html: str, *, key: str = WEBSITE_INDEX_KEY) -> str:
    """Upload the dashboard HTML to the bucket root, public-read. Returns the key."""
    try:
        store.put_text(key, html, content_type="text/html; charset=utf-8", acl="public-read")
    except StorageError:
        store.put_text(key, html, content_type="text/html; charset=utf-8")
    return key


def log_key(round_id: str, role: str) -> str:
    return f"logs/round-{round_id}/{role}.jsonl"


@dataclass
class LogSink:
    """Buffer training log records and flush them as one JSONL object to S3.

    S3 has no append, so the reference trainer accumulates per-step records and
    :meth:`flush` writes the whole JSONL blob (idempotent — the latest flush wins
    for a (round, role) key). Use :meth:`emit` per step.
    """

    store: S3Store
    round_id: str
    role: str
    _records: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self._records is None:
            self._records = []

    def emit(self, record: dict) -> None:
        import json

        self._records.append(json.dumps(record, sort_keys=True, separators=(",", ":")))

    def flush(self) -> str | None:
        if not self._records:
            return None
        key = log_key(self.round_id, self.role)
        self.store.put_text(key, "\n".join(self._records) + "\n", content_type="application/x-ndjson")
        return key


# Eval-pool snapshots: the owner publishes deterministic tar files and an
# index; each tar is bound by SHA256. Validators choose the greatest
# effective_block <= the settlement boundary, independent of polling time.
# Round IDs are hash-derived seeds, so they cannot order snapshot activation.
# Publish only future effective blocks: retroactive changes would make
# replay disagree with validators that already scored the settlement.

POOL_INDEX_KEY = "pool/index.json"
POOL_INDEX_SCHEMA = 2   # v1 keyed snapshots by round_id (non-monotonic; broken)
# The lane-A pool's key prefix. Another pool uses the same layout under its
# own prefix in the same bucket: ``<prefix>/index.json`` +
# ``<prefix>/snapshots/block-<N>.tar``.
POOL_PREFIX = "pool"


def pool_index_key(prefix: str = POOL_PREFIX) -> str:
    return POOL_INDEX_KEY if prefix == POOL_PREFIX else f"{prefix}/index.json"


def pool_snapshot_key(effective_block: int, prefix: str = POOL_PREFIX) -> str:
    return f"{prefix}/snapshots/block-{int(effective_block)}.tar"


@dataclass(frozen=True)
class PoolSnapshotMeta:
    """One published eval-pool snapshot, listed in ``pool/index.json``.

    ``effective_block`` is the epoch-boundary block from which this snapshot is
    active; validators select by it (greatest ``<=`` the round's epoch block).
    """

    effective_block: int
    key: str
    sha256: str
    size_bytes: int
    as_of: str
    n_series: int
    context_length: int
    horizon: int

    @classmethod
    def from_dict(cls, d: dict) -> PoolSnapshotMeta:
        # ``effective_round`` is the retired v1 key; read it as a fallback so an
        # old index still parses (a redeploy republishes with ``effective_block``).
        block = d.get("effective_block", d.get("effective_round"))
        return cls(
            effective_block=int(block),
            key=str(d["key"]),
            sha256=str(d["sha256"]),
            size_bytes=int(d.get("size_bytes", 0)),
            as_of=str(d.get("as_of", "")),
            n_series=int(d.get("n_series", 0)),
            context_length=int(d.get("context_length", 0)),
            horizon=int(d.get("horizon", 0)),
        )


# Anything at or above this is a workflow_dispatch smoke-test sentinel
# (999_999_999_999 in publish-pool.yml), never selectable by a validator.
POOL_SENTINEL_MIN_BLOCK = 10**11


class PoolEntryFrozen(StorageError):
    """A publish would change (or retroactively add) an index entry that is
    within the freeze horizon of the chain head: some validator or the trainer
    may already have resolved it, so the published bytes stay final."""


class SnapshotPruned(StorageError):
    """The round's epoch block precedes every snapshot left in a PRUNED index:
    the snapshot that served it was trimmed out (``pool/index.json`` keeps the
    newest ``max_keep``). Distinct from a read failure and from "no pool":
    the caller must HOLD the round, never pin it to the oldest survivor (which
    is not the snapshot the trainer pinned — a latched ``pool_pin_mismatch``)."""


class PoolIndex(list):
    """:func:`read_pool_index`'s result — a plain sorted list of
    :class:`PoolSnapshotMeta` plus ``pruned_through``: the greatest
    ``effective_block`` ever trimmed out of the index (0 = never trimmed, or
    an index written before the marker existed)."""

    pruned_through: int = 0


def read_pool_index(store: S3Store, prefix: str = POOL_PREFIX) -> list[PoolSnapshotMeta]:
    """Read the snapshot index, sorted by ``effective_block`` (a
    :class:`PoolIndex`, carrying the index's prune marker).

    Returns ``[]`` only when the index is genuinely ABSENT (no snapshot
    published yet). A read that FAILS — auth, network, wrong bucket/region, a
    transient 5xx — raises :class:`StorageError` rather than masquerading as an
    empty index: a read blip treated as "no snapshot" would make the validator
    reject every trainer-pinned round as ``pool_pin_unverifiable``, silently
    self-excluding from consensus.
    """
    try:
        text = store.get_text(pool_index_key(prefix))
    except ObjectNotFound:
        return []
    doc = json.loads(text)
    snaps = [PoolSnapshotMeta.from_dict(s) for s in doc.get("snapshots", [])]
    index = PoolIndex(sorted(snaps, key=lambda s: s.effective_block))
    index.pruned_through = int(doc.get("pruned_through", 0) or 0)
    return index


def select_snapshot(index: list[PoolSnapshotMeta], epoch_block: int, *,
                    pruned_through: int | None = None) -> PoolSnapshotMeta | None:
    """The snapshot active for a round at ``epoch_block`` (its epoch-boundary block
    number): greatest ``effective_block <= epoch_block``.

    When ``epoch_block`` precedes every entry: raises :class:`SnapshotPruned` if
    the index has been trimmed (``pruned_through`` — by default the marker
    :func:`read_pool_index` attaches — is set: the round's snapshot was pruned,
    and the oldest survivor is NOT it); otherwise falls back to the earliest
    snapshot (an index never trimmed, or one predating the marker — a round
    before the first snapshot, so a validator always has a pool). Returns
    ``None`` only for an empty index. The rule is deterministic over a
    monotonic key, so every validator selects the same snapshot for the same
    round regardless of when it polled.
    """
    if not index:
        return None
    eligible = [s for s in index if s.effective_block <= epoch_block]
    if eligible:
        return max(eligible, key=lambda s: s.effective_block)
    if pruned_through is None:
        pruned_through = int(getattr(index, "pruned_through", 0) or 0)
    oldest = min(index, key=lambda s: s.effective_block)
    if pruned_through:
        raise SnapshotPruned(
            f"pool_snapshot_pruned: block {epoch_block} precedes the oldest indexed "
            f"snapshot (block {oldest.effective_block}); the index was trimmed through "
            f"block {pruned_through}")
    return oldest


def publish_pool_snapshot(
    store: S3Store,
    tar_bytes: bytes,
    *,
    effective_block: int,
    as_of: str,
    n_series: int,
    context_length: int,
    horizon: int,
    max_keep: int = 60,
    prefix: str = POOL_PREFIX,
    frozen_before_block: int | None = None,
    allow_replace: bool = True,
) -> PoolSnapshotMeta:
    """Upload a pool snapshot tar and register it in ``pool/index.json``.

    Idempotent per ``effective_block`` (re-publishing replaces that entry). Keeps
    the most recent ``max_keep`` entries in the index (old tars are left in the
    bucket for any validator still resolving an older round; prune out-of-band)
    and records the greatest trimmed ``effective_block`` as ``pruned_through``,
    so :func:`select_snapshot` refuses a round older than the index instead of
    silently pinning the oldest survivor.

    Freeze (consensus guard for repeated publishes): every real entry with
    ``effective_block < frozen_before_block`` is FINAL. Replacing it with other
    bytes, or adding a new entry below that block, raises
    :class:`PoolEntryFrozen` BEFORE anything is written (the tar key is shared
    per block, so even the tar must not be overwritten). Republishing identical
    bytes is a no-op. ``allow_replace=False`` freezes every existing real entry
    (the caller could not establish the chain head). Test sentinels
    (``effective_block >= POOL_SENTINEL_MIN_BLOCK``) are never frozen.
    """
    sha = tar_cid_digest(tar_bytes)
    key = pool_snapshot_key(effective_block, prefix)
    current = read_pool_index(store, prefix)
    existing = next((s for s in current if s.effective_block == int(effective_block)), None)
    if int(effective_block) < POOL_SENTINEL_MIN_BLOCK:
        if existing is not None and existing.sha256 == sha and (
                not allow_replace or (frozen_before_block is not None
                                      and int(effective_block) < int(frozen_before_block))):
            return existing  # identical bytes on a frozen entry: nothing to write
        if frozen_before_block is not None and int(effective_block) < int(frozen_before_block):
            raise PoolEntryFrozen(
                f"pool_entry_frozen: block {effective_block} is within the freeze horizon "
                f"(< {frozen_before_block}); "
                + (f"keeping published sha256 {existing.sha256[:16]}…" if existing is not None
                   else "refusing a new entry that could already be selected"))
        if existing is not None and existing.sha256 != sha and not allow_replace:
            raise PoolEntryFrozen(
                f"pool_entry_frozen: block {effective_block} already published "
                f"(sha256 {existing.sha256[:16]}…) and the chain head is unknown; "
                "not replacing it")
    store.put_bytes(key, tar_bytes, content_type="application/x-tar")

    meta = PoolSnapshotMeta(
        effective_block=int(effective_block),
        key=key,
        sha256=sha,
        size_bytes=len(tar_bytes),
        as_of=as_of,
        n_series=n_series,
        context_length=context_length,
        horizon=horizon,
    )
    pruned_through = int(getattr(current, "pruned_through", 0) or 0)
    index = [s for s in current if s.effective_block != meta.effective_block]
    index.append(meta)
    index.sort(key=lambda s: s.effective_block)
    kept = index[-max_keep:]
    dropped = [s for s in index if s not in kept]
    index = kept
    if dropped:
        pruned_through = max(pruned_through, max(s.effective_block for s in dropped))
    doc = {"schema": POOL_INDEX_SCHEMA, "snapshots": [asdict(s) for s in index]}
    if pruned_through:
        # drop-when-zero: an index never trimmed serialises exactly as before
        doc["pruned_through"] = pruned_through
    store.put_text(pool_index_key(prefix), json.dumps(doc, indent=2, sort_keys=True),
                   content_type="application/json")
    return meta


SNAPSHOT_CACHE_KEEP = 8
_SNAPSHOT_DIR = re.compile(r"^snapshot-(\d+)-[0-9a-f]{12}$")


def fetch_pool_snapshot(store: S3Store, meta: PoolSnapshotMeta, dest_dir: Path | str, *,
                        prune_keep: int = 0) -> Path:
    """Download a snapshot tar, verify its sha256 against the index, and unpack.

    ``prune_keep`` > 0: ``dest_dir`` is one entry of a snapshot CACHE
    directory — afterwards keep only the newest ``prune_keep`` cached
    snapshots there (:func:`prune_snapshot_cache`)."""
    data = store.get_bytes(meta.key)
    got = tar_cid_digest(data)
    if got != meta.sha256:
        raise StorageError(f"pool_snapshot_digest_mismatch: {got} != {meta.sha256}")
    out = unpack_tar_to_dir(data, dest_dir)
    if prune_keep > 0:
        prune_snapshot_cache(Path(dest_dir).parent, keep=prune_keep, protect=Path(dest_dir))
    return out


def prune_snapshot_cache(cache_dir: Path | str, *, keep: int,
                         protect: Path | str | None = None) -> list[Path]:
    """Delete all but the newest ``keep`` ``snapshot-<block>-<sha12>`` dirs
    (by block) in ``cache_dir``; ``protect`` is never deleted. Anything else
    in the directory is left alone. Every cached snapshot is re-fetchable by
    its index entry (sha256-verified), so this only bounds disk.

    2026-12-18: the validator fetched ~8 snapshots a day (77 MB each) and
    deleted none — 309 dirs, ~0.5 GB/day, the box at 1.5 GB free."""
    root = Path(cache_dir)
    try:
        entries = [(int(m.group(1)), d) for d in root.iterdir()
                   if d.is_dir() and (m := _SNAPSHOT_DIR.match(d.name))]
    except OSError:
        return []
    keep_set = {d for _, d in sorted(entries, key=lambda e: e[0], reverse=True)[:max(1, keep)]}
    if protect is not None:
        keep_set.add(Path(protect))
    gone = []
    for _, d in entries:
        if d not in keep_set:
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d)
    return gone


def pool_backup_s3_store(storage: object, *, bucket: str) -> S3Store | None:
    """Build the Cloudflare R2 (S3-compatible) live backup of the eval-pool bucket,
    or ``None`` when no pool backup is configured.

    Enabled by ``[storage] pool_backup_bucket`` (the R2 bucket name); the endpoint,
    region, and credentials are REUSED from the manifest/receipt backup R2
    (``backup_s3_endpoint`` / ``backup_s3_region``, ``BACKUP_S3_ACCESS_KEY`` /
    ``BACKUP_S3_SECRET_KEY``), so a validator that already has the manifest mirror
    working needs no new credentials — only the bucket name. Keyed off
    ``pool_backup_bucket`` (not ``backup_s3_endpoint``, which is already set for the
    manifest mirror) so the pool mirror stays OFF until the bucket is named.
    Returns ``None`` — and :func:`pool_s3_store` returns a plain :class:`S3Store`,
    unchanged — when either the bucket or the backup endpoint is unset.
    """
    bkt = getattr(storage, "pool_backup_bucket", "") or ""
    endpoint = getattr(storage, "backup_s3_endpoint", "") or ""
    if not bkt or not endpoint:
        return None
    region = getattr(storage, "backup_s3_region", "") or "auto"
    cfg = S3Config(
        endpoint=endpoint,
        region=region,
        bucket=bkt,
        access_key_env="BACKUP_S3_ACCESS_KEY",
        secret_key_env="BACKUP_S3_SECRET_KEY",
    )
    return S3Store(cfg)


def pool_s3_store(storage: object, *, bucket: str | None = None) -> S3Store | S3MirrorStore:
    """Build the eval-pool store, with an optional R2 live backup layered on.

    Backend-agnostic: the primary defaults to the Hippius S3 endpoint/credentials,
    but a ``[storage] pool_s3_endpoint`` / ``pool_s3_region`` (e.g. Cloudflare R2)
    and ``POOL_S3_ACCESS_KEY`` / ``POOL_S3_SECRET_KEY`` env override it. When the
    POOL_* env is unset it falls back to the HIPPIUS_S3_* credentials, so a
    Hippius-only operator needs no extra config.

    When ``[storage] pool_backup_bucket`` is set the result is wrapped in an
    :class:`S3MirrorStore` that dual-writes every snapshot tar and ``pool/index.json``
    to a Cloudflare R2 backup and, on a read, falls back to R2 when the primary
    (Hippius) 5xx's — so a Hippius outage does not strand the validator's
    pool-pin gate as ``pool_pin_unverifiable``. With no ``pool_backup_bucket`` this
    is exactly a plain :class:`S3Store`. Every pool call site
    (publisher and validator) builds its store through here.
    """
    bkt = bucket or getattr(storage, "pool_bucket", "") or "cascade-eval-pool"
    use_pool_env = bool(os.environ.get("POOL_S3_ACCESS_KEY"))
    endpoint = getattr(storage, "pool_s3_endpoint", "") or getattr(
        storage, "s3_endpoint", "https://s3.hippius.com"
    )
    region = getattr(storage, "pool_s3_region", "") or getattr(storage, "s3_region", "decentralized")
    cfg = S3Config(
        endpoint=endpoint,
        region=region,
        bucket=bkt,
        access_key_env="POOL_S3_ACCESS_KEY" if use_pool_env else "HIPPIUS_S3_ACCESS_KEY",
        secret_key_env="POOL_S3_SECRET_KEY" if use_pool_env else "HIPPIUS_S3_SECRET_KEY",
    )
    primary = S3Store(cfg)
    mirror = pool_backup_s3_store(storage, bucket=bkt)
    return S3MirrorStore(primary, mirror) if mirror else primary
