"""Causal-Gated Adaptive Memory (CGAM) for VibeMemBench.

Single-file standalone memory system implementing:
1. Execution-Log Hygiene Gate (H1-H4) & Outcome Quarantine (`GOLD_SUBMIT` /
   `SUBMIT_NO_POST_TEST` / `QUARANTINED_INCOMPLETE`).
2. Tier A Universal Repo-Invariant Workspace & Verification Prior (strictly
   grounded in observed clean non-/testbed paths, never fabricated).
3. Stage-1 Causal-Salience Trajectory Digest (<= 12,000 chars) & Dynamic
   Mechanism / Counterfactual Pitfall Distillation, executed in synchronous
   bounded parallel threads inside `_drain_pending()` with atomic mode-tagged
   disk caching (`h1_c1`, `h1_c0`, `h0_c1`).
4. Stage-1.5 Chronological Sleep-Time Consolidation ("Dreaming") & Causal
   Mechanism Graph (`GOVERNS`, `REJECTS_DECOY`, `SUPERSEDES`,
   `SHARES_MECHANISM`), strictly sorted by `(issue_number, session_id)` before
   consolidation to eliminate out-of-order ingestion artifacts.
5. Stage-2 Calibrated Selective Transfer & Soft Workspace Abstention (CST-SWA):
   boilerplate-stripped multi-signal recall (Dense MiniLM + Code-Aware BM25 +
   Clean Entity Overlap + Positive-Only 1-Hop Graph Propagation) + 1-call
   Counterfactual Transferability Judge with zero query/gold echo.

Supported `CGAM_ABLATE` modes:
  `none` (default), `no_abstain`, `no_causal`, `no_hygiene`, `no_consolidate`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import posixpath
import re
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np

from memory_interface import HistorySession, MemoryScope, MemorySystem, RetrievedMemory

_LOG = logging.getLogger("vmb.cgam")

# ---------------------------------------------------------------------------
# Use explicit service settings for v1. The v2 plugin only reads the extraction cache.
# ---------------------------------------------------------------------------
DEFAULT_LLM_CONCURRENCY = 2
DEFAULT_LLM_TIMEOUT = 120.0
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_CACHE_DIR = str(Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "vibemembench")
DEFAULT_MAX_DREAM_CALLS = 8
DEFAULT_RETRY_DELAYS: Tuple[float, ...] = (1.5, 3.0, 6.0, 12.0)

VALID_ABLATE_MODES = frozenset({
    "none",
    "no_abstain",
    "no_causal",
    "no_hygiene",
    "no_consolidate",
})

_MAX_DIGEST_CHARS = 12000
_MAX_PROMPT_CHARS = 13800
_MAX_LLM_OUTPUT_TOKENS = 900
_STAGE1_MAX_TOKENS = 850
_DREAM_MAX_TOKENS = 650
_JUDGE_MAX_TOKENS = 450

_TIER_A_MAX_CHARS = 180
_SWA_MAX_CHARS = 185
_SELECTIVE_HIGH_MAX_CHARS = 1600
_SELECTIVE_MED_MAX_CHARS = 1100

_NEUTRAL_WORKSPACE_LINE = (
    "[Workspace] Verify active repository root before running tests (avoid stale /testbed)."
)
_SWA_CUE_FULL = (
    "[Memory Gate] No closely related historical mechanism found; "
    "inspect the codebase directly from the root above."
)
_SWA_CUE_COMPACT = "[Memory Gate] No close prior mechanism; inspect repo directly."

_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBED_DIM = 384
_EMBED_LOCK = threading.Lock()
_EMBED_MODEL: Any = None

_VEC_CACHE_LOCK = threading.Lock()
_VEC_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_VEC_CACHE_MAX = 32000

_LLM_STATE_LOCK = threading.Lock()
_LLM_CLIENT_CACHE: Dict[Tuple[str, str, float, int], Any] = {}
_LLM_SEM_SIZE: int = 0
_LLM_SEM: Optional[threading.Semaphore] = None


# ---------------------------------------------------------------------------
# Dynamic Environment Readers
# ---------------------------------------------------------------------------
def _env_llm_config() -> Tuple[str, str, str, int, float, bool]:
    api_base = os.getenv("VMB_LLM_API_BASE") or os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("VMB_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("VMB_LLM_MODEL")
    if not (api_base and api_key and model):
        raise RuntimeError(
            "CGAM v1 requires VMB_LLM_API_BASE, VMB_LLM_API_KEY and VMB_LLM_MODEL. "
            "Use cgam_v2 for offline retrieval."
        )
    try:
        concurrency = max(1, int(os.getenv("VMB_LLM_CONCURRENCY", str(DEFAULT_LLM_CONCURRENCY))))
    except ValueError:
        concurrency = DEFAULT_LLM_CONCURRENCY
    try:
        timeout = float(os.getenv("VMB_LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_LLM_TIMEOUT
    enable_thinking = os.getenv("VMB_LLM_ENABLE_THINKING", "0").strip() == "1"
    return api_base, api_key, model, concurrency, timeout, enable_thinking


def _env_cache_config() -> Tuple[bool, Path]:
    enabled = os.getenv("VMB_CACHE_EXTRACT", "1").strip().lower() not in ("0", "false", "no")
    base_dir = Path(os.getenv("VMB_CACHE_DIR", DEFAULT_CACHE_DIR)) / "cgam"
    return enabled, base_dir


def _env_ablate_mode() -> str:
    raw = os.getenv("CGAM_ABLATE", "none").strip().lower()
    if not raw:
        return "none"
    if raw not in VALID_ABLATE_MODES:
        _LOG.warning("Unknown CGAM_ABLATE=%r; falling back to 'none'", raw)
        return "none"
    return raw


def _env_max_dream_calls() -> int:
    try:
        return max(0, int(os.getenv("CGAM_MAX_DREAM_CALLS", str(DEFAULT_MAX_DREAM_CALLS))))
    except ValueError:
        return DEFAULT_MAX_DREAM_CALLS


def _env_retry_delays() -> Tuple[float, ...]:
    raw = os.getenv("CGAM_RETRY_DELAYS", "").strip()
    if not raw:
        return DEFAULT_RETRY_DELAYS
    try:
        vals = tuple(max(0.0, float(x.strip())) for x in raw.split(",") if x.strip())
        return vals
    except ValueError:
        return DEFAULT_RETRY_DELAYS


# ---------------------------------------------------------------------------
# Process-Wide CPU Embedder Singleton & LRU Vector Cache
# ---------------------------------------------------------------------------
def _get_embed_model() -> Any:
    global _EMBED_MODEL
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    with _EMBED_LOCK:
        if _EMBED_MODEL is None:
            from sentence_transformers import SentenceTransformer

            try:
                _EMBED_MODEL = SentenceTransformer(
                    _EMBED_MODEL_NAME, device="cpu", local_files_only=True
                )
            except Exception:
                _EMBED_MODEL = SentenceTransformer(_EMBED_MODEL_NAME, device="cpu")
    return _EMBED_MODEL


def _normalize_vec(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:
        v = v / norm
    return v


def _embed_texts(texts: Sequence[str]) -> List[np.ndarray]:
    if not texts:
        return []
    keys: List[str] = []
    cached: Dict[int, np.ndarray] = {}
    missing_indices: List[int] = []
    missing_texts: List[str] = []

    with _VEC_CACHE_LOCK:
        for idx, t in enumerate(texts):
            norm_t = (t or "").strip() or "empty"
            k = hashlib.sha256(norm_t.encode("utf-8", errors="ignore")).hexdigest()
            keys.append(k)
            hit = _VEC_CACHE.get(k)
            if hit is not None:
                _VEC_CACHE.move_to_end(k)
                cached[idx] = hit
            else:
                missing_indices.append(idx)
                missing_texts.append(norm_t)

    if missing_texts:
        model = _get_embed_model()
        encoded = model.encode(
            missing_texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        encoded_arr = np.asarray(encoded, dtype=np.float32)
        if encoded_arr.ndim == 1:
            encoded_arr = encoded_arr.reshape(1, -1)
        with _VEC_CACHE_LOCK:
            for pos, idx in enumerate(missing_indices):
                vec = _normalize_vec(encoded_arr[pos])
                k = keys[idx]
                _VEC_CACHE[k] = vec
                _VEC_CACHE.move_to_end(k)
                cached[idx] = vec
            while len(_VEC_CACHE) > _VEC_CACHE_MAX:
                _VEC_CACHE.popitem(last=False)

    return [cached[i] for i in range(len(texts))]


def _embed_one(text: str) -> np.ndarray:
    return _embed_texts([text])[0]


# ---------------------------------------------------------------------------
# OpenAI client and concurrency limit for CGAM v1
# ---------------------------------------------------------------------------
def _get_llm_client(api_base: str, api_key: str, timeout: float) -> Any:
    import openai

    key = (api_base, api_key, float(timeout), os.getpid())
    with _LLM_STATE_LOCK:
        client = _LLM_CLIENT_CACHE.get(key)
        if client is None:
            client = openai.OpenAI(
                base_url=api_base,
                api_key=api_key,
                timeout=timeout,
                max_retries=0,
            )
            _LLM_CLIENT_CACHE[key] = client
        return client


def _get_llm_semaphore(concurrency: int) -> threading.Semaphore:
    global _LLM_SEM, _LLM_SEM_SIZE
    with _LLM_STATE_LOCK:
        if _LLM_SEM is None or _LLM_SEM_SIZE != concurrency:
            _LLM_SEM = threading.Semaphore(concurrency)
            _LLM_SEM_SIZE = concurrency
        return _LLM_SEM


# ---------------------------------------------------------------------------
# Regexes, Hygiene Constants, & Boilerplate Stopwords
# ---------------------------------------------------------------------------
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")
_THINK_CLOSED_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.I)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", flags=re.I)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.I)
_INSTRUCTIONS_CLOSED_RE = re.compile(r"<instructions>[\s\S]*?</instructions>", flags=re.I)
_INSTRUCTIONS_UNCLOSED_RE = re.compile(r"<instructions>[\s\S]*$", flags=re.I)
_PR_DESC_RE = re.compile(r"<pr_description>([\s\S]*?)</pr_description>", flags=re.I)
_PR_PREFIX_RE = re.compile(r"(?im)^\s*Consider the following PR description:\s*$")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_CHECKBOX_LINE_RE = re.compile(r"(?m)^\s*[-*]\s*\[[ xX]\]\s+[^\n]*$")
_CHECKBOX_TOKEN_RE = re.compile(r"\[[ xX]\]")
_TEMPLATE_SECTION_RE = re.compile(
    r"(?im)^#{1,4}\s*(?:what operating system[^\n]*|os|environment|"
    r"[^\n#]{0,40}\bversion\b[^\n#]{0,20}|python version|node version|"
    r"system info(?:rmation)?|checklist|additional context|screenshots?|"
    r"have you [^\n]*)[ \t]*\n(?:[ \t]*\n)?(?:(?![ \t]*(?:\n|$))[^\n#][^\n]{0,119}(?:\n|$)){0,4}"
)

_RETURNCODE_TAG_RE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>", flags=re.I)
_WRAPPER_TAG_RE = re.compile(r"</?(?:returncode|output|exception)>", flags=re.I)

_VALID_PATCH_RE = re.compile(
    r"(?:^diff --git |^---\s+\S+[\s\S]*?\n\+\+\+\s+\S+[\s\S]*?\n@@ )",
    flags=re.M,
)

# Hygiene H1: Harness / Container transport errors
_H1_OUTPUT_RE = re.compile(
    r"(?:Command\s+'?\[?'?docker'?,?\s*'?exec'?|"
    r"\bdocker\s+exec\b[^\n]*\|\s*-1\b|"
    r"An error occurred while executing the command:|"
    r"subprocess\.TimeoutExpired|"
    r"Container[^\n]*not running|"
    r"EOF when reading a line)",
    flags=re.I,
)
_H1_CMD_RE = re.compile(r"\bdocker\s+exec\b[^\n]*\|\s*-1\b", flags=re.I)

# Hygiene H2: CLI typo / empty test-collection errors
_H2_COLLECTION_RE = re.compile(
    r"(?i)(?:ERROR:\s*(?:file or directory )?not found:|"
    r"collected 0 items|"
    r"\bno tests ran\b|"
    r"\b0 selected\b|"
    r"\bdeselected\b[^\n]*no tests|"
    r"unrecognized arguments:|"
    r"No module named pytest|"
    r"usage:\s*(?:pytest|go test|cargo test|jest|vitest|phpunit))"
)
_H2_SHELL_TYPO_RE = re.compile(
    r"(?:(?:bash:|sh:|/bin/sh:)[^\n]*(?:command not found|No such file or directory)|"
    r"can't open file '[^']+': \[Errno 2\])"
)
_REPO_TRACEBACK_RE = re.compile(r'File "/(?!usr/|lib/|opt/)[^"]+", line \d+')
_ANY_TRACEBACK_RE = re.compile(r'File "[^"]+", line \d+')

# Hygiene H3: Masked exit-0 constructs & hidden failures
_H3_MASK_CMD_RE = re.compile(
    r"(?:\|\|\s*(?:true\b|:(?=\s|$|[;&|]))|;\s*(?:true|exit\s+0)\b|\|\s*true\b)"
)
_H3_HIDDEN_FAIL_RE = re.compile(
    r"(?m)(?:^\s*(?:FAILED|FAIL)\b|\b[1-9]\d*\s+failed\b|"
    r"test result:\s*FAILED|FAILURES!|collected 0 items|\b0 tests? ran\b)"
)

# Hygiene H4: Legacy /testbed and installed site-packages/dist-packages paths
_H4_TESTBED_RE = re.compile(r"(?:^|[\s'\"(=:/])/testbed(?:/|[\s'\"&;|,)]|$)")
_H4_SITEPKG_RE = re.compile(
    r"(?:/usr/local/lib/python[^/\s]+/site-packages/|/site-packages/|/dist-packages/|"
    r"\bsite-packages(?:/|\b)|\bdist-packages(?:/|\b))"
)

# Universal 9-language test runners
_TEST_RUNNER_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:(?:timeout\s+(?:-k\s+\S+\s+)?\S+\s+)|"
    r"(?:env\s+(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)+)|"
    r"(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)+))*"
    r"(?:"
    r"(?:[A-Za-z0-9_./\-]*python3?(?:\.\d+)?|py)\s+-m\s+(?:pytest|unittest)\b|"
    r"(?:[A-Za-z0-9_./\-]*)pytest\b|"
    r"(?:npx\s+(?:jest|vitest|mocha)|npm\s+(?:run\s+)?test|yarn\s+(?:run\s+)?test|"
    r"pnpm\s+(?:run\s+)?test|node\s+--test|\btap\b)|"
    r"go\s+test\b|"
    r"cargo\s+test\b|"
    r"swift\s+test\b|"
    r"(?:\./)?gradlew?\s+test\b|"
    r"(?:\./)?mvnw?\s+test\b|"
    r"(?:php\s+)?(?:vendor/bin/)?phpunit\b|"
    r"composer\s+test\b"
    r")",
    flags=re.I,
)

# File edit command detection
_EDIT_CMD_RE = re.compile(
    r"(?:\bgit\s+apply\b|(?:^|[;&|]\s*)patch\s+|"
    r"\bsed\s+-i\b|\bperl\s+-pi\b|apply_patch|"
    r"\bcat\s+<<|\btee\s+(?!-a\s+/tmp)|"
    r"open\([^)]*,\s*['\"][wa]['\"]|\.write_text\(|"
    r"(?<!2)>\s*(?!/dev/null|/tmp/|patch\.txt|/testbed/patch\.txt)"
    r"[^\s;&|]+\.(?:py|js|jsx|ts|tsx|go|rs|java|kt|kts|swift|php))",
    flags=re.I,
)

_ROUTINE_CMD_RE = re.compile(
    r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:ls|ll|la|pwd|git\s+status|git\s+branch|"
    r"which|whoami|env|echo|head|tail|wc|find)\b"
)

_PIVOT_REASON_RE = re.compile(
    r"(?i)\b(?:root cause|actually|instead|not the|wrong|turns out|because|"
    r"invariant|fails when|rather than|wait|however|doesn't handle|edge case|rejected)\b"
)

_SALIENT_OBS_LINE_RE = re.compile(
    r"(?:FAILED|FAIL\b|ERROR|Exception|Traceback|AssertionError|panic:|fatal:|"
    r"passed|failed|error\[|TypeError|ValueError|AttributeError|KeyError|"
    r"ImportError|SyntaxError|ok\s+\S+|not ok)",
    flags=re.I,
)

_CD_ABS_RE = re.compile(r"\bcd\s+['\"]?(/[^'\"\s;&|)]+)['\"]?")
_GIT_C_ABS_RE = re.compile(r"\bgit\s+-C\s+['\"]?(/[^'\"\s;&|)]+)['\"]?")
_PWD_LINE_RE = re.compile(r"^(/[^\s]+)$")

_EXCLUDED_ROOTS = frozenset({
    "/", "/tmp", "/root", "/usr", "/etc", "/var", "/bin", "/sbin", "/lib",
    "/lib64", "/opt", "/dev", "/proc", "/sys", "/boot", "/home", "/run",
    "/mnt", "/srv", "/media", "/testbed",
})

_EXCLUDED_DIFF_SUFFIXES = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "cargo.lock",
    "poetry.lock",
    ".snap",
    ".min.js",
    ".min.css",
)

_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|"
    r"(?:^|/)test_[^/]+\.py$|"
    r"_test\.(?:py|go|rs|js|ts|tsx|jsx)$|"
    r"\.(?:test|spec)\.(?:js|ts|tsx|jsx)$|"
    r"(?:Tests?\.swift|Tests?\.java|Tests?\.kt|Test\.php)$",
    flags=re.I,
)

_CODE_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(\[,=:])((?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_.\-]+\."
    r"(?:py|js|jsx|ts|tsx|go|rs|java|kt|kts|swift|php))\b"
)
_BACKTICK_RE = re.compile(r"`([^`\n]{2,80})`")
_CAMEL_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")
_SNAKE_RE = re.compile(r"\b([a-z_][a-z0-9_]*_[a-z0-9_]+)\b")
_ERR_CODE_RE = re.compile(r"\b([A-Z]{1,4}\d{3,5})\b")
_QUAL_ATTR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{1,32}\.[A-Za-z_][A-Za-z0-9_]{1,32})\b")

_ENTITY_STOPWORDS = frozenset({
    # Explicit §4.3 Clean Entity Stopword Set
    "windows", "linux", "macos", "darwin", "ubuntu", "version", "operating",
    "system", "environment", "expected", "actual", "behavior", "behaviour",
    "description", "issue", "error", "warning", "test", "tests", "file",
    "files", "line", "code", "true", "false", "none", "null", "self", "cls",
    "init", "main", "return", "import", "class", "def", "func", "function",
    "method", "type", "value", "name", "data", "config", "default", "check",
    "python", "javascript", "typescript", "golang", "rust", "java", "kotlin",
    "swift", "php",
    # Common prose stopwords
    "the", "and", "for", "with", "that", "this", "from", "when", "not", "are",
    "was", "were", "has", "have", "had", "can", "should", "would", "could",
    "into", "using", "does", "doesn", "only", "also", "more", "some", "each",
    "other", "after", "before", "while", "where", "which", "what", "how",
    "why", "all", "any", "but", "use", "used", "get", "set", "new", "add",
    "fix", "bug", "repo", "patch", "diff", "run", "running", "make", "work",
    "working", "works", "failing", "fails", "fail", "pass", "passed", "case",
    "cases", "when", "then", "than", "there", "their", "them", "they", "will",
    "been", "being", "about", "above", "below", "between", "through", "during",
    "without", "within", "under", "over", "same", "different", "like", "just",
    "need", "needs", "want", "try", "trying", "see", "seen", "show", "shows",
    "output", "input", "result", "results", "current", "currently", "instead",
    "however", "because", "since", "note", "example", "examples", "steps",
    "reproduce", "info", "additional", "context", "checklist", "os", "mac",
})

_VALID_CAUSAL_CARD_TYPES = frozenset({
    "causal_invariant",
    "boundary_disambiguation",
    "counterfactual_pitfall",
    "verification_protocol",
})
_VALID_SURFACE_CARD_TYPES = frozenset({
    "patch_summary",
    "verification_protocol",
})


# ---------------------------------------------------------------------------
# Formal Data Schemas (§3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PairedStep:
    step_idx: int
    reasoning: str
    command: str
    output: str
    returncode: Optional[int]
    exception_type: str
    hygiene: str  # "CLEAN" | "HARNESS_ERR" | "INVOCATION_ERR" | "MASKED_PASS" | "LEGACY_PATH"
    is_edit: bool
    is_test: bool


@dataclass
class WorkspaceObservation:
    session_id: str
    issue_number: int
    outcome_grade: str  # "GOLD_SUBMIT" | "SUBMIT_NO_POST_TEST" | "QUARANTINED_INCOMPLETE"
    observed_roots: List[str]
    test_workdirs: List[str]
    verified_runners: List[str]
    rejected_testbed_hits: int
    root_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class MechanismCard:
    card_id: str
    session_id: str
    issue_number: int
    outcome_grade: str
    card_type: str
    abstract_mechanism: str
    subsystem_scope: List[str]
    decoy_boundaries: List[str]
    counterfactual_guard: str
    verified_test_cmd: str
    keywords: List[str]
    confidence: float
    support_count: int = 1
    is_promoted_invariant: bool = False
    status: str = "active"  # "active" | "merged" | "superseded"
    superseded_by: Optional[str] = None
    merged_from: List[str] = field(default_factory=list)
    merged_issues: List[int] = field(default_factory=list)
    vec: Optional[np.ndarray] = None


@dataclass
class ExtractedSessionBundle:
    session_id: str
    issue_number: int
    outcome_grade: str
    workspace_obs: WorkspaceObservation
    cards: List[MechanismCard]
    arrival_idx: int = 0


@dataclass
class PendingRawSession:
    session_id: str
    issue_number: int
    repo: str
    repo_dirname: str
    language: str
    outcome_grade: str
    workspace_obs: WorkspaceObservation
    digest: str
    issue_clean: str
    submission: str
    steps: List[PairedStep]
    arrival_idx: int


# ---------------------------------------------------------------------------
# Pure-Python Code-Aware Okapi BM25 Index (§8.1)
# ---------------------------------------------------------------------------
def _code_tokenize(text: str, *, drop_stopwords: bool = True) -> List[str]:
    if not text:
        return []
    tokens: List[str] = []
    for raw in re.split(r"[^0-9A-Za-z_./]+", text):
        raw = raw.strip("./_")
        if not raw:
            continue
        low = raw.lower()
        if len(low) >= 2 and (not drop_stopwords or low not in _ENTITY_STOPWORDS):
            tokens.append(low)
        # Split path/qualified segments, CamelCase, and snake_case into sub-tokens
        parts = re.split(r"[/.]+", raw)
        for part in parts:
            if not part:
                continue
            p_low = part.lower()
            if p_low != low and len(p_low) >= 2 and (not drop_stopwords or p_low not in _ENTITY_STOPWORDS):
                tokens.append(p_low)
            camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part)
            camel_split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel_split)
            for sub in re.split(r"[_\s]+", camel_split):
                s_low = sub.lower()
                if (
                    s_low != low
                    and s_low != p_low
                    and len(s_low) >= 2
                    and (not drop_stopwords or s_low not in _ENTITY_STOPWORDS)
                ):
                    tokens.append(s_low)
    return tokens


class _BM25Index:
    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_lens = [len(toks) for toks in docs_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 1.0
        self.tf: List[Counter[str]] = [Counter(toks) for toks in docs_tokens]
        df: Counter[str] = Counter()
        for c in self.tf:
            for term in c:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: List[str]) -> List[float]:
        if self.n_docs == 0 or not query_tokens:
            return [0.0] * self.n_docs
        unique_q = list(dict.fromkeys(query_tokens))
        scores: List[float] = []
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for i in range(self.n_docs):
            tf_i = self.tf[i]
            dl = self.doc_lens[i]
            raw = 0.0
            for term in unique_q:
                freq = tf_i.get(term, 0)
                if freq <= 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                raw += idf * (freq * (self.k1 + 1.0)) / max(1e-9, denom)
            scores.append(raw / (raw + 2.5) if raw > 0.0 else 0.0)
        return scores


# ---------------------------------------------------------------------------
# Text Cleaning, Boilerplate Stripping, & Entity Normalization
# ---------------------------------------------------------------------------
def _strip_ansi(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return _ANSI_RE.sub("", text)


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if t:
                    parts.append(str(t))
        return "\n".join(parts)
    return str(content)


def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def _truncate_word_boundary(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    limit = max(1, max_len - 3)
    cut = text[:limit]
    if " " in cut:
        sp = cut.rfind(" ")
        if sp >= limit // 2:
            cut = cut[:sp]
    return cut.rstrip(" ,;:-") + "..."


def _extract_json_obj(
    raw_text: str,
    required_keys: Optional[Set[str]] = None,
) -> Optional[Dict[str, Any]]:
    cleaned = _strip_thinking(raw_text)
    if not cleaned:
        return None

    def _valid(obj: Any) -> bool:
        if not isinstance(obj, dict):
            return False
        if required_keys:
            return all(k in obj for k in required_keys)
        return True

    # Fast path: try fenced JSON block(s) without discarding full text (M8)
    for fence_m in _FENCE_JSON_RE.finditer(cleaned):
        fenced = fence_m.group(1).strip()
        if not fenced:
            continue
        try:
            parsed = json.loads(fenced)
            if _valid(parsed):
                return parsed
        except Exception:
            continue

    try:
        parsed = json.loads(cleaned)
        if _valid(parsed):
            return parsed
    except Exception:
        pass

    # Balanced outermost JSON object scan respecting quoted strings; never hijack nested child dicts on truncation
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        closed_idx = -1
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        closed_idx = idx
                        break
        if closed_idx == -1:
            # Outermost '{' never closed (truncated output) — abort rather than hijacking inner child dicts
            return None
        candidate = cleaned[start : closed_idx + 1]
        try:
            parsed = json.loads(candidate)
            if _valid(parsed):
                return parsed
        except Exception:
            pass
        # Advance strictly past this closed top-level block (never into its interior)
        start = cleaned.find("{", closed_idx + 1)
    return None


def _strip_instructions_only(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = _INSTRUCTIONS_CLOSED_RE.sub("", s)
    s = _INSTRUCTIONS_UNCLOSED_RE.sub("", s)
    pr_m = _PR_DESC_RE.search(s)
    if pr_m:
        s = pr_m.group(1)
    else:
        s = re.sub(r"</?pr_description>", "", s, flags=re.I)
    s = _PR_PREFIX_RE.sub("", s)
    return s.strip()


def _strip_boilerplate(text: str) -> str:
    s = _strip_instructions_only(text)
    if not s:
        return ""
    s = _HTML_COMMENT_RE.sub("", s)
    s = _TEMPLATE_SECTION_RE.sub("\n", s)
    s = _CHECKBOX_LINE_RE.sub("", s)
    s = _CHECKBOX_TOKEN_RE.sub("", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _BARE_URL_RE.sub("", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _is_legacy_path_str(text: str, repo_is_testbed: bool = False) -> bool:
    if not text:
        return False
    if _H4_SITEPKG_RE.search(text):
        return True
    if not repo_is_testbed and _H4_TESTBED_RE.search(text):
        return True
    return False


def _scrub_legacy_lines(text: str, repo_is_testbed: bool = False) -> str:
    if not text:
        return ""
    kept: List[str] = []
    for line in text.splitlines():
        if _is_legacy_path_str(line, repo_is_testbed=repo_is_testbed):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _normalize_entity_key(raw: str) -> str:
    s = (raw or "").strip().strip("`'\"()[]{}:,;")
    if not s:
        return ""
    s = re.sub(r"^(?:a/|b/|\./)", "", s)
    return s.lower()


def _expand_entity_keys(raw: str, *, use_hygiene: bool = True, repo_is_testbed: bool = False) -> Set[str]:
    if not raw or not isinstance(raw, str):
        return set()
    if use_hygiene and _is_legacy_path_str(raw, repo_is_testbed=repo_is_testbed):
        return set()
    norm = _normalize_entity_key(raw)
    if not norm or len(norm) < 2 or norm in _ENTITY_STOPWORDS:
        return set()
    keys = {norm}
    if "/" in norm:
        base = norm.rsplit("/", 1)[-1]
        if len(base) >= 3 and base not in _ENTITY_STOPWORDS:
            keys.add(base)
        stem = base.rsplit(".", 1)[0] if "." in base else base
        if len(stem) >= 3 and stem not in _ENTITY_STOPWORDS:
            keys.add(stem)
    elif "." in norm:
        parts = [p for p in norm.split(".") if len(p) >= 3 and p not in _ENTITY_STOPWORDS]
        keys.update(parts)
    return keys


def _extract_code_anchors(
    text: str, *, use_hygiene: bool = True, repo_is_testbed: bool = False
) -> Dict[str, float]:
    anchors: Dict[str, float] = {}

    def _add(raw: str, weight: float) -> None:
        for k in _expand_entity_keys(raw, use_hygiene=use_hygiene, repo_is_testbed=repo_is_testbed):
            if k not in anchors or weight > anchors[k]:
                anchors[k] = weight

    for m in _CODE_PATH_RE.finditer(text or ""):
        _add(m.group(1), 2.0)
    for m in _BACKTICK_RE.finditer(text or ""):
        tok = m.group(1).strip()
        if " " not in tok and len(tok) <= 64:
            _add(tok, 1.5)
    for m in _CAMEL_RE.finditer(text or ""):
        _add(m.group(1), 1.5)
    for m in _SNAKE_RE.finditer(text or ""):
        _add(m.group(1), 1.5)
    for m in _ERR_CODE_RE.finditer(text or ""):
        _add(m.group(1), 1.5)
    for m in _QUAL_ATTR_RE.finditer(text or ""):
        _add(m.group(1), 1.5)
    return anchors


# ---------------------------------------------------------------------------
# Trajectory Parsing, Hygiene Gate (H1-H4), & Outcome Quarantine (§4)
# ---------------------------------------------------------------------------
def _extract_issue_number(session: HistorySession) -> int:
    meta_num = (session.meta or {}).get("issue_number")
    if isinstance(meta_num, int) and not isinstance(meta_num, bool):
        return meta_num
    m = re.search(r"(\d+)\s*$", str(session.session_id or "").strip())
    return int(m.group(1)) if m else 0


def _extract_commands_from_assistant(msg: Dict[str, Any]) -> List[Tuple[str, Optional[str]]]:
    cmds: List[Tuple[str, Optional[str]]] = []
    extra = msg.get("extra")
    if isinstance(extra, dict):
        actions = extra.get("actions")
        if isinstance(actions, list):
            for act in actions:
                if isinstance(act, dict):
                    c = act.get("command") or act.get("cmd") or ""
                    if isinstance(c, str) and c.strip():
                        raw_tcid = act.get("tool_call_id")
                        tcid_s = raw_tcid if isinstance(raw_tcid, str) and raw_tcid else None
                        cmds.append((c.strip(), tcid_s))
    if cmds:
        return cmds

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            args_raw = fn.get("arguments")
            cmd = ""
            if isinstance(args_raw, dict):
                cmd = str(args_raw.get("command") or args_raw.get("cmd") or "")
            elif isinstance(args_raw, str):
                try:
                    parsed = json.loads(args_raw)
                    if isinstance(parsed, dict):
                        cmd = str(parsed.get("command") or parsed.get("cmd") or "")
                except Exception:
                    cmd = ""
            if cmd.strip():
                raw_tcid = tc.get("id")
                tcid_s = raw_tcid if isinstance(raw_tcid, str) and raw_tcid else None
                cmds.append((cmd.strip(), tcid_s))
    if cmds:
        return cmds

    content = _content_to_str(msg.get("content"))
    m = re.search(r"```(?:bash|sh|shell)?\s*\n([\s\S]*?)```", content, flags=re.I)
    if m and m.group(1).strip():
        cmds.append((m.group(1).strip(), None))
    return cmds


def _parse_tool_message(msg: Dict[str, Any]) -> Tuple[str, Optional[int], str]:
    extra = msg.get("extra") if isinstance(msg.get("extra"), dict) else {}
    raw_out = extra.get("raw_output")
    content_str = _content_to_str(msg.get("content"))
    if raw_out is None:
        raw_out = content_str
    raw_str = _strip_ansi(raw_out)

    rc = extra.get("returncode")
    if isinstance(rc, bool) or not isinstance(rc, int):
        rc = None
        rc_m = _RETURNCODE_TAG_RE.search(content_str)
        if rc_m:
            try:
                rc = int(rc_m.group(1))
            except ValueError:
                rc = None

    clean_out = _WRAPPER_TAG_RE.sub("", raw_str)
    if rc is not None:
        clean_out = _RETURNCODE_TAG_RE.sub("", clean_out)
    clean_out = clean_out.strip()

    exc_type = ""
    for key in ("exception_type", "exception", "interrupt_type", "exception_info"):
        val = extra.get(key)
        if val is not None and str(val).strip():
            exc_type = str(val).strip()
            break
    return clean_out, rc, exc_type


def _is_test_command(cmd: str) -> bool:
    if not cmd:
        return False
    # Exclude pure echo submission commands
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmd:
        return False
    return bool(_TEST_RUNNER_RE.search(cmd))


def _is_edit_command(cmd: str) -> bool:
    if not cmd:
        return False
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmd:
        return False
    return bool(_EDIT_CMD_RE.search(cmd))


def _classify_step_hygiene(
    *,
    command: str,
    output: str,
    returncode: Optional[int],
    exception_type: str,
    is_test: bool,
    use_hygiene: bool,
    repo_is_testbed: bool,
) -> str:
    if not use_hygiene:
        return "CLEAN"

    # H1 — HARNESS_ERR
    if (
        (returncode is not None and returncode < 0)
        or bool(exception_type)
        or bool(_H1_OUTPUT_RE.search(output))
        or bool(_H1_CMD_RE.search(command))
    ):
        return "HARNESS_ERR"

    # H2 — INVOCATION_ERR
    has_repo_tb = bool(_REPO_TRACEBACK_RE.search(output)) or len(_ANY_TRACEBACK_RE.findall(output)) >= 2
    if not has_repo_tb and (is_test or returncode not in (None, 0)) and _H2_COLLECTION_RE.search(output):
        return "INVOCATION_ERR"
    if (
        returncode in (1, 2, 126, 127)
        and not has_repo_tb
        and _H2_SHELL_TYPO_RE.search(output)
    ):
        return "INVOCATION_ERR"

    # H3 — MASKED_PASS
    if _H3_MASK_CMD_RE.search(command):
        return "MASKED_PASS"
    if is_test and returncode == 0 and _H3_HIDDEN_FAIL_RE.search(output):
        return "MASKED_PASS"

    # H4 — LEGACY_PATH
    if _is_legacy_path_str(command, repo_is_testbed=repo_is_testbed):
        return "LEGACY_PATH"

    return "CLEAN"


def _parse_session(
    session: HistorySession,
    *,
    scope: MemoryScope,
    use_hygiene: bool,
) -> Tuple[str, str, str, List[PairedStep], str]:
    """Parse raw HistorySession into (issue_clean, exit_status, submission, steps, outcome_grade)."""
    messages = session.messages or []
    repo_short = (scope.repo.split("/")[-1] if scope.repo else "").lower()
    repo_is_testbed = scope.repo_dirname.lower() == "testbed" or repo_short == "testbed"

    # 1. Extract issue description from first user message
    raw_issue = ""
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            raw_issue = _content_to_str(msg.get("content"))
            if raw_issue:
                break
    issue_clean = _strip_boilerplate(raw_issue) if use_hygiene else _strip_instructions_only(raw_issue)

    # 2. Extract exit status & submission diff
    exit_status = ""
    submission = ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "exit":
            extra = msg.get("extra") if isinstance(msg.get("extra"), dict) else {}
            es = extra.get("exit_status")
            if isinstance(es, str) and es.strip():
                exit_status = es.strip()
            sub = extra.get("submission")
            if isinstance(sub, str) and sub.strip():
                submission = sub
            elif isinstance(msg.get("content"), str) and msg.get("content").strip():
                submission = msg.get("content")
            break
    if not exit_status:
        es_meta = (session.meta or {}).get("exit_status")
        if isinstance(es_meta, str):
            exit_status = es_meta.strip()

    # 3. Pair assistant messages with matching tool outputs
    tool_by_id: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tcid = msg.get("tool_call_id")
            if isinstance(tcid, str) and tcid:
                tool_by_id[tcid] = (idx, msg)

    used_tool_indices: Set[int] = set()
    steps: List[PairedStep] = []
    step_counter = 0

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        reasoning = _strip_ansi(msg.get("reasoning_content") or "").strip()
        if not reasoning:
            c_txt = _strip_ansi(_content_to_str(msg.get("content"))).strip()
            if c_txt:
                reasoning = re.sub(r"```[\s\S]*?```", "", c_txt).strip()
        commands = _extract_commands_from_assistant(msg)
        if not commands:
            continue

        # Collect following sequential tool messages before next assistant/exit
        seq_tools: List[Tuple[int, Dict[str, Any]]] = []
        j = idx + 1
        while j < len(messages):
            nxt = messages[j]
            if not isinstance(nxt, dict):
                j += 1
                continue
            r = nxt.get("role")
            if r == "tool":
                seq_tools.append((j, nxt))
                j += 1
            else:
                break
        seq_cursor = 0

        for cmd_i, (cmd, tcid) in enumerate(commands):
            matched_tool: Optional[Dict[str, Any]] = None
            if isinstance(tcid, str) and tcid and tcid in tool_by_id:
                t_idx, t_msg = tool_by_id[tcid]
                if t_idx not in used_tool_indices:
                    used_tool_indices.add(t_idx)
                    matched_tool = t_msg
            if matched_tool is None:
                while seq_cursor < len(seq_tools):
                    t_idx, t_msg = seq_tools[seq_cursor]
                    seq_cursor += 1
                    if t_idx not in used_tool_indices:
                        used_tool_indices.add(t_idx)
                        matched_tool = t_msg
                        break

            out_str, rc, exc_type = (
                _parse_tool_message(matched_tool) if matched_tool is not None else ("", None, "")
            )
            is_test = _is_test_command(cmd)
            is_edit = _is_edit_command(cmd)
            hygiene = _classify_step_hygiene(
                command=cmd,
                output=out_str,
                returncode=rc,
                exception_type=exc_type,
                is_test=is_test,
                use_hygiene=use_hygiene,
                repo_is_testbed=repo_is_testbed,
            )
            step_counter += 1
            steps.append(
                PairedStep(
                    step_idx=step_counter,
                    reasoning=reasoning if cmd_i == 0 else "",
                    command=cmd,
                    output=out_str,
                    returncode=rc,
                    exception_type=exc_type,
                    hygiene=hygiene,
                    is_edit=is_edit,
                    is_test=is_test,
                )
            )

    # 4. Outcome classification & quarantine (§4.1)
    has_valid_patch = bool(submission and _VALID_PATCH_RE.search(submission))
    last_edit_idx = 0
    for pos, st in enumerate(steps):
        if st.is_edit:
            last_edit_idx = pos
    has_clean_post_test = any(
        st.is_test and st.hygiene == "CLEAN" and st.returncode == 0
        for st in steps[last_edit_idx:]
    )

    if not use_hygiene:
        # Quarantine disabled under CGAM_ABLATE=no_hygiene
        outcome_grade = "GOLD_SUBMIT" if has_valid_patch else "SUBMIT_NO_POST_TEST"
    else:
        if exit_status == "Submitted" and has_valid_patch and has_clean_post_test:
            outcome_grade = "GOLD_SUBMIT"
        elif exit_status == "Submitted" and has_valid_patch:
            outcome_grade = "SUBMIT_NO_POST_TEST"
        else:
            outcome_grade = "QUARANTINED_INCOMPLETE"

    return issue_clean, exit_status, submission, steps, outcome_grade


# ---------------------------------------------------------------------------
# Tier A Workspace Observation & Parameterized Runner Mining (§5 + Ref. 2)
# ---------------------------------------------------------------------------
def _split_shell_segments(cmd: str) -> List[str]:
    return [seg.strip() for seg in re.split(r"\s*(?:&&|;)\s*", cmd or "") if seg.strip()]


def _abstract_runner_cmd(cmd: str, *, use_hygiene: bool) -> str:
    if not cmd:
        return ""
    segments = _split_shell_segments(cmd)
    chosen = ""
    for seg in segments:
        if _TEST_RUNNER_RE.search(seg):
            chosen = seg
            break
    if not chosen:
        return ""

    # Strip trailing pipes to head/tail/grep/cat/tee and fd redirections
    chosen = re.sub(r"\s*2>&1\b", "", chosen)
    chosen = re.sub(r"\s*>\s*/dev/null\b", "", chosen)
    chosen = re.sub(r"\s*\|\s*(?:head|tail|grep|egrep|fgrep|cat|tee|wc|sed|awk)\b.*$", "", chosen)
    if use_hygiene:
        chosen = re.sub(r"\s*(?:\|\|\s*(?:true|:)|;\s*(?:true|exit\s+0))\s*$", "", chosen)
    # Strip leading timeout wrapper
    chosen = re.sub(r"^\s*timeout\s+(?:-k\s+\S+\s+)?\S+\s+", "", chosen)

    # Parameterize filter flags
    chosen = re.sub(r"(-k\s+)(?:'[^']*'|\"[^\"]*\"|\S+)", r"\1<filter>", chosen)
    chosen = re.sub(
        r"(--(?:testPathPattern|testNamePattern|filter|grep))(=|\s+)(?:'[^']*'|\"[^\"]*\"|\S+)",
        r"\1\2<filter>",
        chosen,
    )
    chosen = re.sub(r"(-run)(=|\s+)(?:'[^']*'|\"[^\"]*\"|\S+)", r"\1\2<TestName>", chosen)
    chosen = re.sub(r"(-Dtest=)(?:'[^']*'|\"[^\"]*\"|\S+)", r"\1<TestName>", chosen)

    # Parameterize concrete test paths & Go packages
    tokens = chosen.split()
    out_tokens: List[str] = []
    seen_test_placeholder = False
    is_go_test = "go" in tokens[:3] and "test" in tokens[:4]
    for tok in tokens:
        if tok.startswith("-") or "=" in tok:
            out_tokens.append(tok)
            continue
        if is_go_test and tok.startswith("./") and tok != "./...":
            if "./<pkg>" not in out_tokens:
                out_tokens.append("./<pkg>")
            continue
        if (
            "::" in tok
            or _TEST_FILE_RE.search(tok)
            or (
                "/" in tok
                and re.search(
                    r"\.(?:py|js|jsx|ts|tsx|go|rs|java|kt|swift|php)$", tok, flags=re.I
                )
            )
        ):
            if not seen_test_placeholder:
                out_tokens.append("<test_path>")
                seen_test_placeholder = True
            continue
        out_tokens.append(tok)

    result = " ".join(out_tokens).strip()
    if use_hygiene and _is_legacy_path_str(result):
        return ""
    return result


def _normalize_abs_dir(path_str: str) -> str:
    if not path_str or not path_str.startswith("/"):
        return ""
    norm = posixpath.normpath(path_str.strip())
    return norm if norm.startswith("/") else ""


def _top_root_segment(abs_dir: str) -> str:
    norm = _normalize_abs_dir(abs_dir)
    if not norm or norm == "/":
        return ""
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return ""
    return "/" + parts[0]


def _build_workspace_obs(
    session: HistorySession,
    issue_number: int,
    outcome_grade: str,
    steps: List[PairedStep],
    submission: str,
    *,
    scope: MemoryScope,
    use_hygiene: bool,
) -> WorkspaceObservation:
    repo_short = (scope.repo.split("/")[-1] if scope.repo else "").lower()
    repo_norm = re.sub(r"[-_]+", "", repo_short)
    dirname_norm = re.sub(r"[-_]+", "", (scope.repo_dirname or "").lower())
    repo_is_testbed = scope.repo_dirname.lower() == "testbed" or repo_short == "testbed"

    rejected_testbed = sum(
        1 for st in steps if (not repo_is_testbed and _H4_TESTBED_RE.search(st.command))
    )

    root_scores: Dict[str, float] = defaultdict(float)
    test_workdirs: List[str] = []
    verified_runners: List[str] = []

    grade_w = (
        2.0
        if outcome_grade == "GOLD_SUBMIT"
        else (1.0 if outcome_grade == "SUBMIT_NO_POST_TEST" else 0.5)
    )

    def _admit_dir(cand_dir: str, *, bonus_test: bool) -> Optional[str]:
        norm = _normalize_abs_dir(cand_dir)
        if not norm or norm == "/":
            return None
        top = _top_root_segment(norm)
        if not top:
            return None
        if use_hygiene:
            if (not repo_is_testbed and top == "/testbed") or top in _EXCLUDED_ROOTS:
                return None
            if _H4_SITEPKG_RE.search(norm):
                return None
        else:
            # Under no_hygiene allow /testbed and site-packages, still skip bare /
            if top in {"/", "/proc", "/sys", "/dev"}:
                return None
        top_clean = re.sub(r"[-_]+", "", top.lstrip("/").lower())
        match_bonus = (
            3.0
            if (
                top_clean
                and (
                    top_clean == repo_norm
                    or top_clean == dirname_norm
                    or (len(repo_norm) >= 4 and repo_norm in top_clean)
                    or (len(top_clean) >= 4 and top_clean in repo_norm)
                )
            )
            else 0.0
        )
        root_scores[top] += grade_w + (1.5 if bonus_test else 0.5) + match_bonus
        return norm

    for st in steps:
        if use_hygiene:
            if st.hygiene != "CLEAN" or st.returncode != 0:
                continue
        else:
            # Under no_hygiene even rc!=0/H1-H4 commands contribute
            if st.returncode is None and not st.command:
                continue

        cmd_dirs: List[str] = []
        for m in _CD_ABS_RE.finditer(st.command):
            d = _admit_dir(m.group(1), bonus_test=st.is_test)
            if d:
                cmd_dirs.append(d)
        for m in _GIT_C_ABS_RE.finditer(st.command):
            d = _admit_dir(m.group(1), bonus_test=st.is_test)
            if d:
                cmd_dirs.append(d)
        if re.search(r"(?:^|[;&|]\s*)pwd(?:\s|$)", st.command):
            lines = [ln.strip() for ln in st.output.splitlines() if ln.strip()]
            if len(lines) == 1 and _PWD_LINE_RE.match(lines[0]):
                d = _admit_dir(lines[0], bonus_test=st.is_test)
                if d:
                    cmd_dirs.append(d)

        if st.is_test:
            if cmd_dirs:
                test_workdirs.append(cmd_dirs[-1])
            runner = _abstract_runner_cmd(st.command, use_hygiene=use_hygiene)
            if runner:
                verified_runners.append(runner)

    # Also inspect absolute paths in +++ submission headers if clean (e.g., +++ /qiskit-terra/...)
    if submission and outcome_grade != "QUARANTINED_INCOMPLETE":
        for m in re.finditer(r"^\+\+\+\s+(/[^\s\t]+)", submission, flags=re.M):
            abs_p = m.group(1)
            top = _top_root_segment(abs_p)
            if top:
                _admit_dir(top, bonus_test=False)

    ordered_roots = [
        r for r, _ in sorted(root_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return WorkspaceObservation(
        session_id=session.session_id,
        issue_number=issue_number,
        outcome_grade=outcome_grade,
        observed_roots=ordered_roots,
        test_workdirs=test_workdirs,
        verified_runners=verified_runners,
        rejected_testbed_hits=rejected_testbed,
        root_scores=dict(root_scores),
    )


def _trim_tier_a_to_budget(
    *,
    canonical_root: str,
    test_workdir: str,
    runner_template: str,
    use_hygiene: bool,
    max_chars: int,
) -> str:
    if not canonical_root:
        return _NEUTRAL_WORKSPACE_LINE[:max_chars]

    show_not_testbed = use_hygiene and (canonical_root != "/testbed")

    def _fmt(root: str, workdir: str, runner: str, include_subdir: bool = True) -> str:
        if show_not_testbed:
            if runner:
                if include_subdir and workdir and workdir != root:
                    return (
                        f"[Workspace] Repo root: {root} (test dir: {workdir}; not /testbed) "
                        f"| Runner: cd {workdir} && {runner}"
                    )
                wd = workdir or root
                return f"[Workspace] Repo root: {root} (not /testbed) | Runner: cd {wd} && {runner}"
            return f"[Workspace] Repo root: {root} (Note: /testbed is not the active checkout)."
        else:
            if runner:
                wd = workdir or root
                return f"[Workspace] Repo root: {root} | Runner: cd {wd} && {runner}"
            return f"[Workspace] Repo root: {root}"

    cand = _fmt(canonical_root, test_workdir, runner_template, include_subdir=True)
    if len(cand) <= max_chars:
        return cand

    # 1) Drop separate "(test dir: ...)" parenthetical if present
    cand = _fmt(canonical_root, test_workdir, runner_template, include_subdir=False)
    if len(cand) <= max_chars:
        return cand

    # 2) Trim runner flags cleanly on whitespace boundaries
    if runner_template:
        toks = runner_template.split()
        while len(toks) > 1:
            toks.pop()
            cand = _fmt(canonical_root, test_workdir, " ".join(toks), include_subdir=False)
            if len(cand) <= max_chars:
                return cand
        # 3) Try concise form without redundant `cd {root} &&`
        if show_not_testbed:
            short_runner = f"[Workspace] Repo root: {canonical_root} (not /testbed) | Runner: {runner_template}"
            if len(short_runner) <= max_chars:
                return short_runner
            toks = runner_template.split()
            while len(toks) > 1:
                toks.pop()
                short_runner = f"[Workspace] Repo root: {canonical_root} (not /testbed) | Runner: {' '.join(toks)}"
                if len(short_runner) <= max_chars:
                    return short_runner

    # 4) Fallback without runner
    minimal = _fmt(canonical_root, "", "", include_subdir=False)
    if len(minimal) <= max_chars:
        return minimal
    if show_not_testbed:
        ultra = f"[Workspace] Repo root: {canonical_root} (not /testbed)."
        if len(ultra) <= max_chars:
            return ultra
    return minimal[:max_chars]


def _rebuild_tier_a(
    observations: Sequence[WorkspaceObservation],
    *,
    use_hygiene: bool,
) -> Dict[str, str]:
    if not observations:
        return {
            "canonical_root": "",
            "test_workdir": "",
            "runner_template": "",
            "rendered_text": _NEUTRAL_WORKSPACE_LINE,
            "source_session_id": "",
        }

    root_totals: Dict[str, float] = defaultdict(float)
    root_latest_issue: Dict[str, int] = {}
    root_latest_sid: Dict[str, str] = {}

    for obs in observations:
        for r, sc in obs.root_scores.items():
            root_totals[r] += sc
            if r not in root_latest_issue or obs.issue_number >= root_latest_issue[r]:
                root_latest_issue[r] = obs.issue_number
                root_latest_sid[r] = obs.session_id

    latest_obs = max(observations, key=lambda o: (o.issue_number, o.session_id))

    if not root_totals:
        # Refinement 2: NEVER fabricate unobserved canonical_root!
        return {
            "canonical_root": "",
            "test_workdir": "",
            "runner_template": "",
            "rendered_text": _NEUTRAL_WORKSPACE_LINE,
            "source_session_id": latest_obs.session_id,
        }

    canonical_root = sorted(
        root_totals.keys(),
        key=lambda r: (-root_totals[r], -root_latest_issue.get(r, 0), r),
    )[0]

    # Determine test_workdir (>= 60% consistent child subdir of canonical_root)
    subdir_counts: Counter[str] = Counter()
    total_test_dirs = 0
    for obs in observations:
        for wd in obs.test_workdirs:
            if wd == canonical_root or wd.startswith(canonical_root + "/"):
                subdir_counts[wd] += 1
                total_test_dirs += 1

    test_workdir = canonical_root
    if total_test_dirs > 0:
        top_wd, top_cnt = sorted(subdir_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if top_wd != canonical_root and (top_cnt / total_test_dirs) >= 0.60:
            test_workdir = top_wd

    # Rank parameterized runner templates across distinct issue_numbers
    runner_issues: Dict[str, Set[int]] = defaultdict(set)
    runner_weights: Dict[str, float] = defaultdict(float)
    runner_latest_issue: Dict[str, int] = {}
    runner_latest_sid: Dict[str, str] = {}

    min_iss = min(o.issue_number for o in observations)
    max_iss = max(o.issue_number for o in observations)
    span = max(1, max_iss - min_iss)

    for obs in observations:
        gw = (
            1.0
            if obs.outcome_grade == "GOLD_SUBMIT"
            else (0.72 if obs.outcome_grade == "SUBMIT_NO_POST_TEST" else 0.35)
        )
        rec = (obs.issue_number - min_iss) / span
        for r_cmd in set(obs.verified_runners):
            runner_issues[r_cmd].add(obs.issue_number)
            runner_weights[r_cmd] += gw + 0.15 * rec
            if r_cmd not in runner_latest_issue or obs.issue_number >= runner_latest_issue[r_cmd]:
                runner_latest_issue[r_cmd] = obs.issue_number
                runner_latest_sid[r_cmd] = obs.session_id

    runner_template = ""
    if runner_weights:
        runner_template = sorted(
            runner_weights.keys(),
            key=lambda rc: (
                -len(runner_issues[rc]),
                -runner_weights[rc],
                -runner_latest_issue.get(rc, 0),
                rc,
            ),
        )[0]

    rendered = _trim_tier_a_to_budget(
        canonical_root=canonical_root,
        test_workdir=test_workdir,
        runner_template=runner_template,
        use_hygiene=use_hygiene,
        max_chars=_TIER_A_MAX_CHARS,
    )
    source_sid = (
        runner_latest_sid.get(runner_template)
        or root_latest_sid.get(canonical_root)
        or latest_obs.session_id
    )
    return {
        "canonical_root": canonical_root,
        "test_workdir": test_workdir,
        "runner_template": runner_template,
        "rendered_text": rendered,
        "source_session_id": source_sid,
    }


# ---------------------------------------------------------------------------
# Stage-1 Causal-Salience Trajectory Digest Builder (<= 12,000 chars, §6.1)
# ---------------------------------------------------------------------------
def _extract_salient_obs(output: str, *, max_chars: int = 240, use_hygiene: bool = True, repo_is_testbed: bool = False) -> str:
    txt = _scrub_legacy_lines(output, repo_is_testbed=repo_is_testbed) if use_hygiene else (output or "")
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return ""
    salient = [ln for ln in lines if _SALIENT_OBS_LINE_RE.search(ln)]
    if salient:
        picked = salient[-4:] if len(salient) > 4 else salient
    else:
        picked = lines[:2] + (lines[-2:] if len(lines) > 2 else [])
    joined = " | ".join(picked)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


@dataclass
class _DiffFileBlock:
    path: str
    is_test: bool
    lines: List[str]


def _parse_unified_diff_blocks(
    submission: str,
    *,
    use_hygiene: bool,
    repo_is_testbed: bool,
) -> List[_DiffFileBlock]:
    if not submission:
        return []
    raw_lines = submission.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    blocks: List[_DiffFileBlock] = []
    cur_path = ""
    cur_lines: List[str] = []

    def _clean_diff_path(raw_p: str) -> str:
        p = raw_p.strip().split("\t")[0].strip()
        p = re.sub(r"^(?:a/|b/)", "", p)
        if p == "/dev/null":
            return ""
        # Strip leading /<repo_root>/ if absolute repo path (e.g., /qiskit-terra/qiskit/...)
        if p.startswith("/") and not p.startswith(("/tmp/", "/testbed/")):
            parts = p.lstrip("/").split("/", 1)
            if len(parts) == 2:
                p = parts[1]
        return p

    def _flush() -> None:
        nonlocal cur_path, cur_lines
        if not cur_path or not cur_lines:
            cur_path = ""
            cur_lines = []
            return
        low = cur_path.lower()
        if any(low.endswith(suf) for suf in _EXCLUDED_DIFF_SUFFIXES):
            cur_path = ""
            cur_lines = []
            return
        if use_hygiene and _is_legacy_path_str(cur_path, repo_is_testbed=repo_is_testbed):
            cur_path = ""
            cur_lines = []
            return
        blocks.append(
            _DiffFileBlock(
                path=cur_path,
                is_test=bool(_TEST_FILE_RE.search(cur_path)),
                lines=cur_lines,
            )
        )
        cur_path = ""
        cur_lines = []

    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if ln.startswith("diff --git "):
            _flush()
            m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
            cur_path = _clean_diff_path(m.group(2) if m else "")
            cur_lines = [f"FILE: {cur_path}"] if cur_path else []
            i += 1
            continue
        if ln.startswith("--- ") and i + 1 < len(raw_lines) and raw_lines[i + 1].startswith("+++ "):
            # Start of plain unified diff (without preceding diff --git)
            if not cur_lines:
                plus_path = _clean_diff_path(raw_lines[i + 1][4:])
                minus_path = _clean_diff_path(ln[4:])
                cur_path = plus_path or minus_path
                cur_lines = [f"FILE: {cur_path}"] if cur_path else []
            else:
                # Could be a second file in a multi-file plain unified diff
                if any(l.startswith("@@ ") for l in cur_lines):
                    _flush()
                    plus_path = _clean_diff_path(raw_lines[i + 1][4:])
                    minus_path = _clean_diff_path(ln[4:])
                    cur_path = plus_path or minus_path
                    cur_lines = [f"FILE: {cur_path}"] if cur_path else []
            i += 2
            continue
        if cur_path and (ln.startswith("@@ ") or ln.startswith("+") or ln.startswith("-")):
            if not (ln.startswith("+++ ") or ln.startswith("--- ")):
                cur_lines.append(ln)
        i += 1
    _flush()
    return blocks


def _render_diff_block_set(
    blocks: Sequence[_DiffFileBlock],
    *,
    budget: int,
    use_causal: bool,
) -> str:
    if not blocks or budget <= 0:
        return ""
    out_parts: List[str] = []
    used = 0
    for blk in blocks:
        if use_causal:
            # Keep FILE header + @@ headers + both '-' deleted and '+' added lines
            kept = [blk.lines[0]]
            for ln in blk.lines[1:]:
                if ln.startswith("@@ ") or ln.startswith("-") or ln.startswith("+"):
                    kept.append(ln[:200])
        else:
            # CGAM_ABLATE=no_causal: strip '-' deletions, keep only up to 3 '+' lines/file
            kept = [blk.lines[0]]
            plus_cnt = 0
            for ln in blk.lines[1:]:
                if ln.startswith("+") and not ln.startswith("+++"):
                    kept.append(ln[:160])
                    plus_cnt += 1
                    if plus_cnt >= 3:
                        break
        chunk = "\n".join(kept)
        if used + len(chunk) + 1 <= budget:
            out_parts.append(chunk)
            used += len(chunk) + 1
        else:
            rem = budget - used - 1
            if rem >= 80:
                out_parts.append(chunk[: rem - 3].rstrip() + "...")
                used = budget
            break
    return "\n".join(out_parts)


def _build_digest(
    *,
    session_id: str,
    issue_number: int,
    outcome_grade: str,
    issue_clean: str,
    steps: Sequence[PairedStep],
    submission: str,
    workspace_obs: WorkspaceObservation,
    scope: MemoryScope,
    use_hygiene: bool,
    use_causal: bool,
) -> str:
    repo_short = (scope.repo.split("/")[-1] if scope.repo else "").lower()
    repo_is_testbed = scope.repo_dirname.lower() == "testbed" or repo_short == "testbed"

    # Block 1 — Boilerplate-Stripped Issue Core (<= 1,400 chars)
    b1_text = issue_clean.strip()
    if len(b1_text) > 1400:
        b1_text = b1_text[:950].rstrip() + "\n...\n" + b1_text[-445:].lstrip()
    block1 = f"=== ISSUE ===\n{b1_text}"

    # Block 2 — Salience-Ranked Decision & Reasoning Steps (<= 4,200 chars)
    candidate_steps = [
        st for st in steps if (not use_hygiene or st.hygiene == "CLEAN")
    ]
    # Detect test transitions (fail -> pass or pass -> fail)
    test_indices = [i for i, st in enumerate(candidate_steps) if st.is_test]
    transition_step_ids: Set[int] = set()
    for pos in range(1, len(test_indices)):
        prev_st = candidate_steps[test_indices[pos - 1]]
        cur_st = candidate_steps[test_indices[pos]]
        if prev_st.returncode is not None and cur_st.returncode is not None:
            if (prev_st.returncode == 0) != (cur_st.returncode == 0):
                transition_step_ids.add(prev_st.step_idx)
                transition_step_ids.add(cur_st.step_idx)

    edit_positions = {i for i, st in enumerate(candidate_steps) if st.is_edit}
    n_cand = len(candidate_steps)
    scored: List[Tuple[float, int, PairedStep]] = []
    for pos, st in enumerate(candidate_steps):
        sc = 0.0
        if st.step_idx in transition_step_ids:
            sc += 5.0
        if st.is_edit:
            sc += 4.0
        if use_causal and st.reasoning and _PIVOT_REASON_RE.search(st.reasoning):
            sc += 3.5
        if (pos + 1) in edit_positions or pos >= max(0, n_cand - 2):
            sc += 2.0
        if (
            st.returncode == 0
            and not st.is_edit
            and not st.is_test
            and _ROUTINE_CMD_RE.match(st.command)
            and len(st.reasoning) < 60
        ):
            sc -= 3.0
        # Slight bonus for test runs even without transition
        if st.is_test:
            sc += 1.0
        scored.append((sc, st.step_idx, st))

    # Pick highest salience steps up to 4,200 chars, then sort chronologically
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_entries: List[Tuple[int, str]] = []
    b2_budget = 4200
    b2_used = 0
    for _, s_idx, st in scored:
        cmd_s = st.command.replace("\n", " ")[:140]
        obs_s = _extract_salient_obs(
            st.output, max_chars=240, use_hygiene=use_hygiene, repo_is_testbed=repo_is_testbed
        )
        rc_label = str(st.returncode) if st.returncode is not None else "?"
        lines = [f"[S{s_idx} rc={rc_label}] CMD: {cmd_s}"]
        if use_causal and st.reasoning:
            reas_s = st.reasoning.replace("\n", " ")[:380]
            lines.append(f"REASON: {reas_s}")
        if obs_s:
            lines.append(f"OBS: {obs_s}")
        entry = "\n".join(lines)
        if b2_used + len(entry) + 1 <= b2_budget:
            chosen_entries.append((s_idx, entry))
            b2_used += len(entry) + 1
        elif b2_used == 0:
            chosen_entries.append((s_idx, entry[:b2_budget]))
            break

    chosen_entries.sort(key=lambda kv: kv[0])
    block2 = "=== KEY STEPS ===\n" + "\n".join(e for _, e in chosen_entries)

    # Block 3 — Source-First Full Unified Diff (<= 4,800 chars)
    diff_blocks = _parse_unified_diff_blocks(
        submission, use_hygiene=use_hygiene, repo_is_testbed=repo_is_testbed
    )
    src_blocks = [b for b in diff_blocks if not b.is_test]
    tst_blocks = [b for b in diff_blocks if b.is_test]
    src_budget = 3400 if tst_blocks else 4800
    src_rendered = _render_diff_block_set(src_blocks, budget=src_budget, use_causal=use_causal)
    rem_budget = max(0, 4800 - len(src_rendered) - 20)
    tst_rendered = _render_diff_block_set(
        tst_blocks, budget=min(1400, rem_budget) if src_rendered else min(4800, rem_budget), use_causal=use_causal
    )
    diff_parts = []
    if src_rendered:
        diff_parts.append("[Source Diff]\n" + src_rendered)
    if tst_rendered:
        diff_parts.append("[Test Diff]\n" + tst_rendered)
    block3 = "=== UNIFIED DIFF ===\n" + ("\n".join(diff_parts) if diff_parts else "(no diff)")

    # Block 4 — Clean Verification & Outcome Metadata (<= 600 chars)
    clean_pass = [
        st.command.replace("\n", " ")[:120]
        for st in candidate_steps
        if st.is_test and st.returncode == 0
    ]
    clean_fail = [
        st.command.replace("\n", " ")[:120]
        for st in candidate_steps
        if st.is_test and st.returncode not in (None, 0)
    ]
    b4_lines = [
        f"Session: {session_id} | Issue: #{issue_number} | Grade: {outcome_grade}",
    ]
    if workspace_obs.observed_roots:
        b4_lines.append(f"Observed Root: {workspace_obs.observed_roots[0]}")
    if workspace_obs.verified_runners:
        uniq_runners = list(dict.fromkeys(workspace_obs.verified_runners))[:3]
        b4_lines.append("Clean Runner Templates: " + " ; ".join(uniq_runners))
    if clean_pass:
        b4_lines.append("Clean rc=0 Tests: " + " ; ".join(list(dict.fromkeys(clean_pass))[-2:]))
    if clean_fail:
        b4_lines.append("Clean rc!=0 Tests: " + " ; ".join(list(dict.fromkeys(clean_fail))[-2:]))
    b4_body = "\n".join(b4_lines)[:570]
    block4 = f"=== CLEAN VERIFICATION SUMMARY ===\n{b4_body}"

    digest = f"{block1}\n\n{block2}\n\n{block3}\n\n{block4}"
    if len(digest) > _MAX_DIGEST_CHARS:
        digest = digest[:_MAX_DIGEST_CHARS]
    return digest


# ---------------------------------------------------------------------------
# LLM Prompts (§6.2, §7.1, §8.3)
# ---------------------------------------------------------------------------
_STAGE1_SYSTEM_CAUSAL = """You are a senior software-systems memory distiller. From this bug-fix trajectory (issue, reasoning pivots, full -/+ unified diff, clean tests), distill 1-3 concise Mechanism Cards for future repo maintenance.

RULES:
1. Emit ONLY supported card_type(s):
   - "causal_invariant": root-cause mechanism & reusable invariant (prefer 1/bugfix).
   - "boundary_disambiguation": owning module/symbol vs decoy files/symbols ruled out in reasoning.
   - "counterfactual_pitfall": rejected hypothesis, symptom workaround, or edge-case trap avoided.
   - "verification_protocol": non-obvious scoped test command/fixture/flag (skip trivial cmds).
2. Omit PR numbers, debug scripts, OS/version info, and /testbed or site-packages paths.
3. Capture WHY '-' deleted code failed vs WHY '+' added invariant works.
4. counterfactual_guard: 1 concise sentence warning against symptom fixes or decoy modules.
5. verified_test_cmd: verbatim from Clean Verification Summary (or ""); never invent commands.
6. Return STRICT JSON matching the schema below only."""

_STAGE1_SYSTEM_SURFACE = """You are a software-systems memory distiller. Given a historical bug-fix trajectory (issue summary, trajectory actions, added lines, and test results), distill 1 to 3 concise patch summary cards for future maintenance of the same repository.

STRICT RULES:
1. Choose ONLY the card_type(s) supported by this episode:
   - "patch_summary": concise summary of what files/symbols were changed and what behavior was updated.
   - "verification_protocol": scoped test command or fixture used to verify the change (ONLY if meaningful).
2. Generalize away PR numbers, temporary debug scripts, OS/version metadata, and /testbed or site-packages paths.
3. verified_test_cmd MUST come verbatim from the Clean Verification Summary (or "" if none). Never invent commands.
4. Return STRICT JSON matching the schema below and nothing else."""

_DREAM_SYSTEM = """You are performing offline sleep-time memory consolidation ("Dreaming") for a software repository.
Given a NEW verified Mechanism Card (higher issue number) and 1-3 OLDER cards sharing the same module/symbol, decide how their contracts relate:
- "COMPLEMENT": both address distinct valid behaviors/edge cases; keep both active.
- "EVOLVE_MERGE": both describe overlapping fragments of the same evolving invariant (e.g., two cases of the same rule/parser); synthesize 1 cleaner unified card covering BOTH edge cases so future agents do NOT overfit to a single narrow PR workaround.
- "SUPERSEDE": the newer PR explicitly changed/replaced the older contract, API behavior, or test command; mark the older card superseded.

Return STRICT JSON:
{
  "decisions": [
    {
      "old_card_id": "...",
      "action": "COMPLEMENT|EVOLVE_MERGE|SUPERSEDE",
      "unified_mechanism": "required only if EVOLVE_MERGE (<=260 chars)",
      "unified_guard": "required only if EVOLVE_MERGE (<=180 chars)"
    }
  ]
}"""

_JUDGE_SYSTEM = """You are a strict Precision Transferability Gate for a coding agent.
Receiving irrelevant or misleading historical notes causes the agent to chase wrong modules or apply incomplete symptom patches. Your job is to classify each candidate memory card for the target issue:

- "HIGH": Shares the SAME module/subsystem or directly governs the failing mechanism/dataflow; actionable localization or critical invariant.
- "MEDIUM": Plausibly related subsystem or cautionary pitfall guard; useful as a non-prescriptive warning, provided the agent verifies boundaries first.
- "LOW": Weakly related or overly generic; injecting it risks exploration drift.
- "DISTRACTOR": Unrelated module, superficial word match (e.g., generic error/OS word), or different mechanism altogether.

Also set "use_test_cmd": true ONLY if the card's verified_test_cmd clearly targets the target issue's subsystem (never pin an unrelated test module!).
Do NOT quote target text back; return STRICT JSON only:
{"cards": [{"card_id": "...", "grade": "HIGH|MEDIUM|LOW|DISTRACTOR", "use_test_cmd": true}]}"""


# ---------------------------------------------------------------------------
# Main MemorySystem Implementation
# ---------------------------------------------------------------------------
class CGAMMemorySystem(MemorySystem):
    """Causal-Gated Adaptive Memory (CGAM) for VibeMemBench."""

    def __init__(self) -> None:
        self.ablate_mode: str = _env_ablate_mode()
        self.use_hygiene: bool = self.ablate_mode != "no_hygiene"
        self.use_causal: bool = self.ablate_mode != "no_causal"
        self.use_consolidate: bool = self.ablate_mode != "no_consolidate"
        self.use_abstain: bool = self.ablate_mode != "no_abstain"
        self.mode_tag: str = f"h{int(self.use_hygiene)}_c{int(self.use_causal)}"
        self._stores: Dict[str, Dict[str, Any]] = {}
        self._store_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Per-user_id State Management (Strict Namespace Isolation)
    # ------------------------------------------------------------------
    def _get_or_init_store(self, scope: MemoryScope) -> Dict[str, Any]:
        with self._store_lock:
            st = self._stores.get(scope.user_id)
            if st is None:
                st = {
                    "pending_raw": [],        # List[PendingRawSession]
                    "drained_bundles": [],    # List[ExtractedSessionBundle] (immutable copies)
                    "cards": {},              # Dict[str, MechanismCard]
                    "graph": nx.MultiDiGraph(),
                    "workspace_obs": [],      # List[WorkspaceObservation]
                    "tier_a_prior": {
                        "canonical_root": "",
                        "test_workdir": "",
                        "runner_template": "",
                        "rendered_text": _NEUTRAL_WORKSPACE_LINE,
                        "source_session_id": "",
                    },
                    "active_ids": [],         # List[str]
                    "vec_matrix": None,       # Optional[np.ndarray]
                    "bm25": None,             # Optional[_BM25Index]
                    "min_issue_num": None,    # Optional[int]
                    "max_issue_num": None,    # Optional[int]
                    "drained_max_key": None,  # Optional[Tuple[int, str]]
                    "sessions_count": 0,
                    "arrival_seq": 0,
                    "dirty": False,
                }
                self._stores[scope.user_id] = st
            return st

    def count(self) -> Optional[int]:
        total = 0
        for st in self._stores.values():
            total += len(st["pending_raw"])
            total += sum(1 for c in st["cards"].values() if c.status == "active")
        return total

    # ------------------------------------------------------------------
    # Public API: add() — Zero-Network Deterministic Parsing & Queuing
    # ------------------------------------------------------------------
    def add(self, session: HistorySession, *, scope: MemoryScope) -> None:
        st = self._get_or_init_store(scope)
        issue_num = _extract_issue_number(session)
        issue_clean, _exit_status, submission, steps, outcome_grade = _parse_session(
            session, scope=scope, use_hygiene=self.use_hygiene
        )
        ws_obs = _build_workspace_obs(
            session,
            issue_num,
            outcome_grade,
            steps,
            submission,
            scope=scope,
            use_hygiene=self.use_hygiene,
        )
        digest = _build_digest(
            session_id=session.session_id,
            issue_number=issue_num,
            outcome_grade=outcome_grade,
            issue_clean=issue_clean,
            steps=steps,
            submission=submission,
            workspace_obs=ws_obs,
            scope=scope,
            use_hygiene=self.use_hygiene,
            use_causal=self.use_causal,
        )
        arrival_idx = st["arrival_seq"]
        st["arrival_seq"] += 1
        st["pending_raw"].append(
            PendingRawSession(
                session_id=session.session_id,
                issue_number=issue_num,
                repo=scope.repo,
                repo_dirname=scope.repo_dirname,
                language=scope.language,
                outcome_grade=outcome_grade,
                workspace_obs=ws_obs,
                digest=digest,
                issue_clean=issue_clean,
                submission=submission,
                steps=steps,
                arrival_idx=arrival_idx,
            )
        )
        st["sessions_count"] += 1
        if st["min_issue_num"] is None or issue_num < st["min_issue_num"]:
            st["min_issue_num"] = issue_num
        if st["max_issue_num"] is None or issue_num > st["max_issue_num"]:
            st["max_issue_num"] = issue_num
        st["dirty"] = True

    # ------------------------------------------------------------------
    # LLM call with bounded concurrency and retries
    # ------------------------------------------------------------------
    def _call_llm_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> Optional[Dict[str, Any]]:
        api_base, api_key, model, concurrency, timeout, enable_thinking = _env_llm_config()
        cap_tokens = min(max(64, int(max_tokens)), _MAX_LLM_OUTPUT_TOKENS)

        # Enforce hard 13,800 char context safety cap (well under 16,384 tokens)
        if len(system_prompt) + len(user_prompt) > _MAX_PROMPT_CHARS:
            allow_u = max(500, _MAX_PROMPT_CHARS - len(system_prompt))
            user_prompt = user_prompt[:allow_u]

        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": cap_tokens,
        }
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        client = _get_llm_client(api_base, api_key, timeout)
        sem = _get_llm_semaphore(concurrency)
        delays = _env_retry_delays()

        for attempt in range(len(delays) + 1):
            try:
                with sem:
                    resp = client.chat.completions.create(**kwargs)
                raw = ""
                finish_reason = None
                if resp and getattr(resp, "choices", None):
                    choice0 = resp.choices[0]
                    finish_reason = getattr(choice0, "finish_reason", None)
                    msg = choice0.message
                    raw = getattr(msg, "content", None) or ""
                req_keys = {"decisions"} if '"decisions"' in system_prompt else ({"cards"} if '"cards"' in system_prompt else None)
                parsed = _extract_json_obj(raw, required_keys=req_keys)
                if parsed is not None:
                    return parsed
                _LOG.warning(
                    "CGAM LLM returned unparseable/truncated JSON (finish_reason=%s, attempt %d/%d)",
                    finish_reason,
                    attempt + 1,
                    len(delays) + 1,
                )
            except Exception as exc:
                _LOG.warning(
                    "CGAM LLM error (attempt %d/%d): %s",
                    attempt + 1,
                    len(delays) + 1,
                    exc,
                )
            if attempt < len(delays):
                time.sleep(delays[attempt])
        return None

    # ------------------------------------------------------------------
    # Stage-1 Cache & Extraction Helpers (Pure per-Session)
    # ------------------------------------------------------------------
    def _cache_path_for(self, session_id: str, digest: str) -> Path:
        _, cache_dir = _env_cache_config()
        safe_sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id or "unknown")
        h12 = hashlib.sha256((digest or "").encode("utf-8", errors="ignore")).hexdigest()[:12]
        return cache_dir / f"{self.mode_tag}_{safe_sid}_{h12}.json"

    def _load_stage1_cache(self, path: Path) -> Optional[List[Dict[str, Any]]]:
        enabled, _ = _env_cache_config()
        if not enabled or not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if (
                isinstance(data, dict)
                and data.get("used_llm") is True
                and data.get("mode_tag") == self.mode_tag
                and isinstance(data.get("cards"), list)
                and len(data["cards"]) > 0
            ):
                return data["cards"]
        except Exception as exc:
            _LOG.debug("Ignoring unreadable cache file %s: %s", path, exc)
        return None

    def _save_stage1_cache(self, path: Path, cards_payload: List[Dict[str, Any]]) -> None:
        enabled, _ = _env_cache_config()
        if not enabled or not cards_payload:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(f"{path}.tmp.{os.getpid()}.{threading.get_ident()}")
            payload = {
                "used_llm": True,
                "mode_tag": self.mode_tag,
                "cards": cards_payload,
            }
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception as exc:
            _LOG.warning("Failed writing CGAM cache %s: %s", path, exc)

    def _sanitize_card_text(self, text: str, *, max_len: int, repo_is_testbed: bool) -> str:
        s = re.sub(r"\s+", " ", (text or "")).strip()
        if self.use_hygiene:
            if not repo_is_testbed:
                s = re.sub(
                    r"(?:(?<=^)|(?<=[\s'\"(\[`=:,]))[^\s'\"`()\[\]&;|,]*?/testbed(?:/[^\s'\"`()\[\]&;|,]*)?",
                    " ",
                    s,
                )
            s = re.sub(
                r"(?:(?<=^)|(?<=[\s'\"(\[`=:,]))[^\s'\"`()\[\]&;|,]*?(?:/site-packages|/dist-packages|\bsite-packages|\bdist-packages)(?:/[^\s'\"`()\[\]&;|,]*)?",
                " ",
                s,
            )
            s = re.sub(r"(?:'\s*'|\"\s*\"|`\s*`|\(\s*\)|\[\s*\])", " ", s)
            s = _H1_OUTPUT_RE.sub(" ", s)
            s = _H2_COLLECTION_RE.sub(" ", s)
            s = _H3_MASK_CMD_RE.sub(" ", s)
            s = re.sub(r"\s+", " ", s).strip()
        return _truncate_word_boundary(s, max_len)

    def _sanitize_scope_list(
        self, items: Any, *, max_items: int, repo_is_testbed: bool
    ) -> List[str]:
        if not isinstance(items, list):
            return []
        out: List[str] = []
        seen: Set[str] = set()
        for raw in items:
            if not isinstance(raw, str):
                continue
            val = raw.strip().strip("`")
            if not val:
                continue
            if self.use_hygiene and _is_legacy_path_str(val, repo_is_testbed=repo_is_testbed):
                continue
            val = re.sub(r"^(?:a/|b/|\./)", "", val)
            k = val.lower()
            if k in seen or (self.use_hygiene and k in _ENTITY_STOPWORDS):
                continue
            seen.add(k)
            out.append(val[:120])
            if len(out) >= max_items:
                break
        return out

    def _sanitize_test_cmd(
        self,
        cmd: Any,
        *,
        allowed_runners: Sequence[str],
        clean_pass_cmds: Sequence[str],
        repo_is_testbed: bool,
    ) -> str:
        if not isinstance(cmd, str):
            return ""
        s = re.sub(r"\s+", " ", cmd).strip()
        if not s:
            return ""
        if self.use_hygiene:
            if (
                _is_legacy_path_str(s, repo_is_testbed=repo_is_testbed)
                or _H3_MASK_CMD_RE.search(s)
                or _H1_CMD_RE.search(s)
                or _H1_OUTPUT_RE.search(s)
                or _H2_COLLECTION_RE.search(s)
            ):
                return ""
            # Only allow test commands grounded in observed clean commands/runners if available
            if not _TEST_RUNNER_RE.search(s):
                return ""
            if allowed_runners or clean_pass_cmds:
                s_low = s.lower()
                grounded = any(
                    r.lower() in s_low or s_low in r.lower()
                    for r in list(allowed_runners) + list(clean_pass_cmds)
                )
                if not grounded:
                    # Still allow if it shares the exact runner binary with an observed clean runner
                    runner_tok = _abstract_runner_cmd(s, use_hygiene=True)
                    if not runner_tok or not any(
                        runner_tok.split()[0].lower() == r.split()[0].lower()
                        for r in allowed_runners
                        if r.split()
                    ):
                        return ""
            # M10: strip trailing display pipes & redirections cleanly
            s = re.sub(r"\s*2>&1\b", "", s)
            s = re.sub(r"\s*>\s*/dev/null\b", "", s)
            s = re.sub(r"\s*\|\s*(?:head|tail|grep|egrep|fgrep|cat|tee|wc)\b.*$", "", s).strip()
        # Trim strictly on whitespace token boundaries to <= 160 chars (never mid-filename)
        if len(s) > 160:
            toks = s.split()
            kept: List[str] = []
            cur_len = 0
            for tok in toks:
                add_len = len(tok) + (1 if kept else 0)
                if cur_len + add_len > 160:
                    break
                kept.append(tok)
                cur_len += add_len
            s = " ".join(kept)
        return s

    def _build_quarantined_cards(self, raw: PendingRawSession) -> List[MechanismCard]:
        """QUARANTINED_INCOMPLETE: NEVER call fix LLM; at most 1 low-conf pitfall if clean post-edit fail."""
        last_edit_pos = -1
        for i, st in enumerate(raw.steps):
            if st.is_edit:
                last_edit_pos = i
        if last_edit_pos < 0:
            return []

        repo_short = (raw.repo.split("/")[-1] if raw.repo else "").lower()
        repo_is_testbed = raw.repo_dirname.lower() == "testbed" or repo_short == "testbed"

        for i in range(last_edit_pos, len(raw.steps)):
            st = raw.steps[i]
            if st.hygiene == "CLEAN" and st.is_test and st.returncode not in (None, 0):
                # Require explicit reasoning >= 80 chars on this step or adjacent edit step
                reas = st.reasoning if len(st.reasoning) >= 80 else (
                    raw.steps[last_edit_pos].reasoning
                    if len(raw.steps[last_edit_pos].reasoning) >= 80
                    else ""
                )
                if len(reas) < 80:
                    continue
                obs = _extract_salient_obs(
                    st.output, max_chars=160, use_hygiene=True, repo_is_testbed=repo_is_testbed
                )
                anchors = list(
                    _extract_code_anchors(
                        f"{reas} {obs}", use_hygiene=True, repo_is_testbed=repo_is_testbed
                    ).keys()
                )[:5]
                mech = self._sanitize_card_text(
                    f"Incomplete prior attempt hit unresolved test failure: {obs or 'failing assertion after edit'}.",
                    max_len=240,
                    repo_is_testbed=repo_is_testbed,
                )
                guard = (
                    "Avoid repeating the unresolved edit pattern without verifying the failing test invariant first."
                    if self.use_causal
                    else ""
                )
                return [
                    MechanismCard(
                        card_id=f"{raw.session_id}#0",
                        session_id=raw.session_id,
                        issue_number=raw.issue_number,
                        outcome_grade="QUARANTINED_INCOMPLETE",
                        card_type="counterfactual_pitfall" if self.use_causal else "patch_summary",
                        abstract_mechanism=mech,
                        subsystem_scope=anchors[:3],
                        decoy_boundaries=[],
                        counterfactual_guard=guard,
                        verified_test_cmd="",
                        keywords=anchors[:6],
                        confidence=0.25,
                        merged_issues=[raw.issue_number],
                    )
                ]
        return []

    def _build_fallback_cards(self, raw: PendingRawSession) -> List[MechanismCard]:
        """Deterministic heuristic fallback when Stage-1 LLM is unavailable (NEVER disk-cached)."""
        repo_short = (raw.repo.split("/")[-1] if raw.repo else "").lower()
        repo_is_testbed = raw.repo_dirname.lower() == "testbed" or repo_short == "testbed"

        diff_blocks = _parse_unified_diff_blocks(
            raw.submission, use_hygiene=self.use_hygiene, repo_is_testbed=repo_is_testbed
        )
        src_paths = [b.path for b in diff_blocks if not b.is_test][:4]
        if not src_paths:
            src_paths = [b.path for b in diff_blocks][:4]

        # Extract modified symbols from diff hunk headers or issue
        diff_text = "\n".join("\n".join(b.lines[:12]) for b in diff_blocks[:3])
        anchors = _extract_code_anchors(
            f"{raw.issue_clean[:500]} {diff_text}",
            use_hygiene=self.use_hygiene,
            repo_is_testbed=repo_is_testbed,
        )
        scope_items = list(src_paths)
        for k in anchors:
            if k not in [s.lower() for s in scope_items] and len(scope_items) < 5:
                scope_items.append(k)

        first_sent = ""
        for ln in raw.issue_clean.splitlines():
            t = ln.strip().lstrip("#").strip()
            if len(t) >= 12:
                first_sent = t.split(". ")[0].strip()
                break
        if not first_sent:
            first_sent = f"Updated {', '.join(src_paths[:2]) or 'repository module'}"

        # Under no_hygiene, allow raw uncleaned step output/commands to be visible in fallback
        if not self.use_hygiene:
            raw_hint = ""
            for st in raw.steps:
                if st.command or st.output:
                    snippet = (st.command + " " + st.output).strip()
                    if any(
                        tok in snippet
                        for tok in ("docker exec", "ERROR: not found", "|| true", "/testbed", "site-packages")
                    ):
                        raw_hint = snippet[:140]
                        break
            mech_base = f"{first_sent[:160]} (files: {', '.join(src_paths[:3]) or 'n/a'})"
            if raw_hint:
                mech_base = f"{mech_base} | log: {raw_hint}"
            mech = mech_base[:260]
            best_cmd = ""
            for st in raw.steps:
                if st.is_test or "|| true" in st.command or "/testbed" in st.command:
                    best_cmd = st.command[:140]
                    break
            if not best_cmd and raw.workspace_obs.verified_runners:
                best_cmd = raw.workspace_obs.verified_runners[0]
        else:
            mech = self._sanitize_card_text(
                f"{first_sent[:180]} (scope: {', '.join(src_paths[:3]) or 'repo module'}).",
                max_len=260,
                repo_is_testbed=repo_is_testbed,
            )
            best_cmd = raw.workspace_obs.verified_runners[0] if raw.workspace_obs.verified_runners else ""

        guard = ""
        if self.use_causal:
            guard = self._sanitize_card_text(
                f"Verify root-cause behavior in {', '.join(src_paths[:2]) or 'the owning module'} rather than patching superficial symptoms.",
                max_len=180,
                repo_is_testbed=repo_is_testbed,
            )

        base_conf = 1.0 if raw.outcome_grade == "GOLD_SUBMIT" else 0.72
        card_type = "causal_invariant" if self.use_causal else "patch_summary"
        kw = [
            t
            for t in _code_tokenize(f"{first_sent} {' '.join(scope_items)}", drop_stopwords=self.use_hygiene)
        ]
        kw = list(dict.fromkeys(kw))[:8]
        return [
            MechanismCard(
                card_id=f"{raw.session_id}#0",
                session_id=raw.session_id,
                issue_number=raw.issue_number,
                outcome_grade=raw.outcome_grade,
                card_type=card_type,
                abstract_mechanism=mech,
                subsystem_scope=scope_items[:5],
                decoy_boundaries=[],
                counterfactual_guard=guard,
                verified_test_cmd=best_cmd,
                keywords=kw,
                confidence=base_conf,
                merged_issues=[raw.issue_number],
            )
        ]

    def _hydrate_cards_from_dicts(
        self,
        raw: PendingRawSession,
        raw_cards: List[Dict[str, Any]],
    ) -> List[MechanismCard]:
        repo_short = (raw.repo.split("/")[-1] if raw.repo else "").lower()
        repo_is_testbed = raw.repo_dirname.lower() == "testbed" or repo_short == "testbed"
        valid_types = _VALID_CAUSAL_CARD_TYPES if self.use_causal else _VALID_SURFACE_CARD_TYPES
        default_type = "causal_invariant" if self.use_causal else "patch_summary"
        base_conf = 1.0 if raw.outcome_grade == "GOLD_SUBMIT" else (
            0.72 if raw.outcome_grade == "SUBMIT_NO_POST_TEST" else 0.25
        )
        clean_pass_cmds = [
            st.command.replace("\n", " ").strip()
            for st in raw.steps
            if (not self.use_hygiene or st.hygiene == "CLEAN")
            and st.is_test
            and st.returncode == 0
        ]

        cards: List[MechanismCard] = []
        for idx, item in enumerate(raw_cards[:3]):
            if not isinstance(item, dict):
                continue
            ctype = str(item.get("card_type") or default_type).strip().lower()
            if ctype not in valid_types:
                ctype = default_type
            mech = self._sanitize_card_text(
                str(item.get("abstract_mechanism") or ""),
                max_len=260,
                repo_is_testbed=repo_is_testbed,
            )
            if len(mech) < 12:
                continue
            sub_scope = self._sanitize_scope_list(
                item.get("subsystem_scope"), max_items=5, repo_is_testbed=repo_is_testbed
            )
            if self.use_causal:
                decoys = self._sanitize_scope_list(
                    item.get("decoy_boundaries"), max_items=3, repo_is_testbed=repo_is_testbed
                )
                # Ensure decoy_boundaries does not overlap subsystem_scope
                scope_low = {s.lower() for s in sub_scope}
                decoys = [d for d in decoys if d.lower() not in scope_low]
                guard = self._sanitize_card_text(
                    str(item.get("counterfactual_guard") or ""),
                    max_len=180,
                    repo_is_testbed=repo_is_testbed,
                )
            else:
                decoys = []
                guard = ""

            vcmd = self._sanitize_test_cmd(
                item.get("verified_test_cmd"),
                allowed_runners=raw.workspace_obs.verified_runners,
                clean_pass_cmds=clean_pass_cmds,
                repo_is_testbed=repo_is_testbed,
            )
            kws = self._sanitize_scope_list(
                item.get("keywords"), max_items=8, repo_is_testbed=repo_is_testbed
            )
            if not kws:
                kws = list(
                    dict.fromkeys(
                        _code_tokenize(f"{mech} {' '.join(sub_scope)}", drop_stopwords=self.use_hygiene)
                    )
                )[:8]

            cards.append(
                MechanismCard(
                    card_id=f"{raw.session_id}#{len(cards)}",
                    session_id=raw.session_id,
                    issue_number=raw.issue_number,
                    outcome_grade=raw.outcome_grade,
                    card_type=ctype,
                    abstract_mechanism=mech,
                    subsystem_scope=sub_scope,
                    decoy_boundaries=decoys,
                    counterfactual_guard=guard,
                    verified_test_cmd=vcmd,
                    keywords=kws,
                    confidence=base_conf,
                    merged_issues=[raw.issue_number],
                )
            )
        return cards

    def _extract_bundle(self, raw: PendingRawSession) -> ExtractedSessionBundle:
        """Pure stateless Stage-1 single-session distillation (thread-safe for parallel drain)."""
        # Quarantine Gate: never call fix LLM on QUARANTINED_INCOMPLETE sessions
        if self.use_hygiene and raw.outcome_grade == "QUARANTINED_INCOMPLETE":
            q_cards = self._build_quarantined_cards(raw)
            return ExtractedSessionBundle(
                session_id=raw.session_id,
                issue_number=raw.issue_number,
                outcome_grade=raw.outcome_grade,
                workspace_obs=raw.workspace_obs,
                cards=q_cards,
                arrival_idx=raw.arrival_idx,
            )

        cache_path = self._cache_path_for(raw.session_id, raw.digest)
        cached_dicts = self._load_stage1_cache(cache_path)
        if cached_dicts is not None:
            cards = self._hydrate_cards_from_dicts(raw, cached_dicts)
            if cards:
                return ExtractedSessionBundle(
                    session_id=raw.session_id,
                    issue_number=raw.issue_number,
                    outcome_grade=raw.outcome_grade,
                    workspace_obs=raw.workspace_obs,
                    cards=cards,
                    arrival_idx=raw.arrival_idx,
                )

        if self.use_causal:
            sys_prompt = _STAGE1_SYSTEM_CAUSAL
            schema_txt = (
                '{\n'
                '  "cards": [\n'
                '    {\n'
                '      "card_type": "causal_invariant|boundary_disambiguation|counterfactual_pitfall|verification_protocol",\n'
                '      "abstract_mechanism": "1-2 concise sentences (<=260 chars) stating the reusable mechanism/invariant.",\n'
                '      "subsystem_scope": ["exact/module/path.py", "SymbolName"],\n'
                '      "decoy_boundaries": ["adjacent/wrong/file_or_symbol"],\n'
                '      "counterfactual_guard": "1 concise sentence (<=180 chars) warning against narrow symptom fixes or decoy paths.",\n'
                '      "verified_test_cmd": "exact clean scoped test command or empty string",\n'
                '      "keywords": ["clean_code_token_1"]\n'
                '    }\n'
                '  ]\n'
                '}'
            )
        else:
            sys_prompt = _STAGE1_SYSTEM_SURFACE
            schema_txt = (
                '{\n'
                '  "cards": [\n'
                '    {\n'
                '      "card_type": "patch_summary|verification_protocol",\n'
                '      "abstract_mechanism": "1-2 concise sentences (<=260 chars) summarizing what was changed.",\n'
                '      "subsystem_scope": ["exact/module/path.py", "SymbolName"],\n'
                '      "verified_test_cmd": "exact clean scoped test command or empty string",\n'
                '      "keywords": ["clean_code_token_1"]\n'
                '    }\n'
                '  ]\n'
                '}'
            )

        header_txt = f"Repo: {raw.repo} ({raw.language}) | Issue #{raw.issue_number} | Grade: {raw.outcome_grade}\n"
        footer_txt = f"\n\nOutput JSON schema:\n{schema_txt}"
        max_digest_for_prompt = max(
            500, _MAX_PROMPT_CHARS - len(sys_prompt) - len(header_txt) - len(footer_txt)
        )
        digest_for_prompt = raw.digest[:max_digest_for_prompt]
        user_prompt = f"{header_txt}{digest_for_prompt}{footer_txt}"

        parsed = self._call_llm_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=_STAGE1_MAX_TOKENS,
        )
        cards: List[MechanismCard] = []
        used_llm = False
        if parsed and isinstance(parsed.get("cards"), list):
            cards = self._hydrate_cards_from_dicts(raw, parsed["cards"])
            if cards:
                used_llm = True

        if used_llm:
            cache_payload = [
                {
                    "card_type": c.card_type,
                    "abstract_mechanism": c.abstract_mechanism,
                    "subsystem_scope": c.subsystem_scope,
                    "decoy_boundaries": c.decoy_boundaries,
                    "counterfactual_guard": c.counterfactual_guard,
                    "verified_test_cmd": c.verified_test_cmd,
                    "keywords": c.keywords,
                }
                for c in cards
            ]
            self._save_stage1_cache(cache_path, cache_payload)
        else:
            # Heuristic fallback: NEVER write fallback output to disk cache!
            cards = self._build_fallback_cards(raw)

        return ExtractedSessionBundle(
            session_id=raw.session_id,
            issue_number=raw.issue_number,
            outcome_grade=raw.outcome_grade,
            workspace_obs=raw.workspace_obs,
            cards=cards,
            arrival_idx=raw.arrival_idx,
        )

    # ------------------------------------------------------------------
    # Stage-1.5 Chronological Dreaming Consolidation & Graph (§7)
    # ------------------------------------------------------------------
    @staticmethod
    def _card_embed_text(card: MechanismCard) -> str:
        parts = [card.abstract_mechanism]
        if card.subsystem_scope:
            parts.append("Scope: " + ", ".join(card.subsystem_scope))
        if card.counterfactual_guard:
            parts.append("Guard: " + card.counterfactual_guard)
        if card.keywords:
            parts.append("Keywords: " + " ".join(card.keywords))
        return " | ".join(p for p in parts if p)

    @staticmethod
    def _card_bm25_text(card: MechanismCard) -> str:
        return " ".join(
            [
                card.abstract_mechanism,
                " ".join(card.subsystem_scope),
                card.counterfactual_guard,
                " ".join(card.keywords),
            ]
        )

    def _card_governed_entities(
        self, card: MechanismCard, *, repo_is_testbed: bool = False
    ) -> Set[str]:
        ents: Set[str] = set()
        for item in card.subsystem_scope:
            ents.update(
                _expand_entity_keys(item, use_hygiene=self.use_hygiene, repo_is_testbed=repo_is_testbed)
            )
        if not ents:
            ents.update(
                _extract_code_anchors(
                    card.abstract_mechanism,
                    use_hygiene=self.use_hygiene,
                    repo_is_testbed=repo_is_testbed,
                ).keys()
            )
        return ents

    def _card_decoy_entities(
        self, card: MechanismCard, *, repo_is_testbed: bool = False
    ) -> Set[str]:
        ents: Set[str] = set()
        for item in card.decoy_boundaries:
            ents.update(
                _expand_entity_keys(item, use_hygiene=self.use_hygiene, repo_is_testbed=repo_is_testbed)
            )
        return ents

    @staticmethod
    def _entity_kind(key: str) -> str:
        if "/" in key or re.search(r"\.(?:py|js|ts|tsx|jsx|go|rs|java|kt|swift|php)$", key):
            return "path"
        if re.match(r"^[a-z]{1,4}\d{3,5}$", key):
            return "err"
        return "symbol"

    def _attach_card_to_graph(
        self,
        graph: nx.MultiDiGraph,
        card: MechanismCard,
        *,
        repo_is_testbed: bool,
    ) -> Tuple[Set[str], Set[str]]:
        cnode = f"card:{card.card_id}"
        if graph.has_node(cnode):
            # M7: remove stale GOVERNS / REJECTS_DECOY edges before re-attaching
            for u, v, k in list(graph.out_edges(cnode, keys=True)):
                if k in ("GOVERNS", "REJECTS_DECOY"):
                    graph.remove_edge(u, v, key=k)
        graph.add_node(
            cnode,
            kind="card",
            issue_number=card.issue_number,
            card_type=card.card_type,
        )
        gov_keys = self._card_governed_entities(card, repo_is_testbed=repo_is_testbed)
        dec_keys = self._card_decoy_entities(card, repo_is_testbed=repo_is_testbed) - gov_keys
        for k in sorted(gov_keys):
            enode = f"ent:{k}"
            if not graph.has_node(enode):
                graph.add_node(enode, kind="entity", raw=k, ent_kind=self._entity_kind(k))
            graph.add_edge(cnode, enode, key="GOVERNS")
        for k in sorted(dec_keys):
            enode = f"ent:{k}"
            if not graph.has_node(enode):
                graph.add_node(enode, kind="entity", raw=k, ent_kind=self._entity_kind(k))
            graph.add_edge(cnode, enode, key="REJECTS_DECOY")
        return gov_keys, dec_keys

    @staticmethod
    def _remove_shares_edges(graph: nx.MultiDiGraph, card_id: str) -> None:
        cnode = f"card:{card_id}"
        if not graph.has_node(cnode):
            return
        to_remove: List[Tuple[str, str, str]] = []
        for u, v, k in list(graph.out_edges(cnode, keys=True)):
            if k == "SHARES_MECHANISM":
                to_remove.append((u, v, k))
        for u, v, k in list(graph.in_edges(cnode, keys=True)):
            if k == "SHARES_MECHANISM":
                to_remove.append((u, v, k))
        for u, v, k in to_remove:
            if graph.has_edge(u, v, key=k):
                graph.remove_edge(u, v, key=k)

    def _clone_bundle(self, bundle: ExtractedSessionBundle) -> ExtractedSessionBundle:
        cloned_cards = [
            MechanismCard(
                card_id=c.card_id,
                session_id=c.session_id,
                issue_number=c.issue_number,
                outcome_grade=c.outcome_grade,
                card_type=c.card_type,
                abstract_mechanism=c.abstract_mechanism,
                subsystem_scope=list(c.subsystem_scope),
                decoy_boundaries=list(c.decoy_boundaries),
                counterfactual_guard=c.counterfactual_guard,
                verified_test_cmd=c.verified_test_cmd,
                keywords=list(c.keywords),
                confidence=c.confidence,
                support_count=c.support_count,
                is_promoted_invariant=c.is_promoted_invariant,
                status=c.status,
                superseded_by=c.superseded_by,
                merged_from=list(c.merged_from),
                merged_issues=list(c.merged_issues),
                vec=c.vec,
            )
            for c in bundle.cards
        ]
        return ExtractedSessionBundle(
            session_id=bundle.session_id,
            issue_number=bundle.issue_number,
            outcome_grade=bundle.outcome_grade,
            workspace_obs=copy.deepcopy(bundle.workspace_obs),
            cards=cloned_cards,
            arrival_idx=bundle.arrival_idx,
        )

    def _consolidate_bundles(
        self,
        st: Dict[str, Any],
        bundles: Sequence[ExtractedSessionBundle],
        *,
        scope: MemoryScope,
    ) -> None:
        repo_short = (scope.repo.split("/")[-1] if scope.repo else "").lower()
        repo_is_testbed = scope.repo_dirname.lower() == "testbed" or repo_short == "testbed"
        graph: nx.MultiDiGraph = st["graph"]
        cards_map: Dict[str, MechanismCard] = st["cards"]

        # Append workspace observations & refresh Tier A
        for b in bundles:
            st["workspace_obs"].append(b.workspace_obs)
        st["tier_a_prior"] = _rebuild_tier_a(
            st["workspace_obs"], use_hygiene=self.use_hygiene
        )

        # Bypass consolidation under CGAM_ABLATE=no_consolidate
        if not self.use_consolidate:
            for b in bundles:
                for card in b.cards:
                    cards_map[card.card_id] = card
                    self._attach_card_to_graph(graph, card, repo_is_testbed=repo_is_testbed)
            self._finalize_indices(st)
            return

        # Track governed / decoy sets for active cards
        gov_cache: Dict[str, Set[str]] = {}
        dec_cache: Dict[str, Set[str]] = {}
        for cid, c in cards_map.items():
            if c.status == "active":
                gov_cache[cid] = self._card_governed_entities(c, repo_is_testbed=repo_is_testbed)
                dec_cache[cid] = self._card_decoy_entities(c, repo_is_testbed=repo_is_testbed) - gov_cache[cid]

        merge_compat_group = {"causal_invariant", "boundary_disambiguation", "patch_summary"}
        dream_candidates: List[Tuple[int, float, int, str, List[str]]] = []

        for b in bundles:
            for card in b.cards:
                if card.card_id in cards_map:
                    continue
                c_vec = card.vec
                if c_vec is None:
                    c_vec = _embed_one(self._card_embed_text(card))
                    card.vec = c_vec
                c_scope_set = {s.lower() for s in card.subsystem_scope if s}

                # Step A — Near-Duplicate Merge & Invariant Promotion (Zero LLM Cost)
                best_match: Optional[MechanismCard] = None
                best_cos = -1.0
                for cid in sorted(cards_map.keys()):
                    m = cards_map[cid]
                    if m.status != "active" or m.vec is None:
                        continue
                    types_ok = (m.card_type == card.card_type) or (
                        m.card_type in merge_compat_group and card.card_type in merge_compat_group
                    )
                    if not types_ok:
                        continue
                    cos = float(np.dot(c_vec, m.vec))
                    if cos < 0.88:
                        continue
                    m_scope_set = {s.lower() for s in m.subsystem_scope if s}
                    union_n = len(c_scope_set | m_scope_set)
                    jacc = (len(c_scope_set & m_scope_set) / union_n) if union_n > 0 else 1.0
                    if jacc >= 0.50 and (cos > best_cos or (cos == best_cos and (best_match is None or m.card_id < best_match.card_id))):
                        best_cos = cos
                        best_match = m

                if best_match is not None:
                    # M6: guard against duplicate re-ingestion of the exact same card_id
                    if card.card_id == best_match.card_id:
                        continue
                    best_match.support_count += 1
                    if card.issue_number not in best_match.merged_issues:
                        best_match.merged_issues.append(card.issue_number)
                    best_match.issue_number = max(best_match.issue_number, card.issue_number)
                    best_match.merged_from.append(card.card_id)
                    if len(set(best_match.merged_issues)) >= 2:
                        best_match.is_promoted_invariant = True
                        best_match.confidence = min(1.0, best_match.confidence + 0.12)
                    if card.verified_test_cmd:
                        best_match.verified_test_cmd = card.verified_test_cmd
                    # Union scopes/decoys/keywords deterministically
                    best_match.subsystem_scope = list(
                        dict.fromkeys(best_match.subsystem_scope + card.subsystem_scope)
                    )[:5]
                    if self.use_causal:
                        scope_low = {s.lower() for s in best_match.subsystem_scope}
                        best_match.decoy_boundaries = [
                            d
                            for d in dict.fromkeys(best_match.decoy_boundaries + card.decoy_boundaries)
                            if d.lower() not in scope_low
                        ][:3]
                    best_match.keywords = list(
                        dict.fromkeys(best_match.keywords + card.keywords)
                    )[:8]
                    g_k, d_k = self._attach_card_to_graph(
                        graph, best_match, repo_is_testbed=repo_is_testbed
                    )
                    gov_cache[best_match.card_id] = g_k
                    dec_cache[best_match.card_id] = d_k

                    card.status = "merged"
                    card.superseded_by = best_match.card_id
                    cards_map[card.card_id] = card
                    continue

                # Step B — Insert Active Card & Queue Subsystem Conflict/Evolution Candidates
                cards_map[card.card_id] = card
                c_gov, c_dec = self._attach_card_to_graph(
                    graph, card, repo_is_testbed=repo_is_testbed
                )
                gov_cache[card.card_id] = c_gov
                dec_cache[card.card_id] = c_dec

                overlap_earlier: List[Tuple[int, float, str]] = []
                share_candidates: List[Tuple[int, float, str]] = []

                for oid in sorted(cards_map.keys()):
                    if oid == card.card_id:
                        continue
                    old = cards_map[oid]
                    if old.status != "active" or old.vec is None:
                        continue
                    cos = float(np.dot(c_vec, old.vec))
                    o_gov = gov_cache.get(oid, set())
                    o_dec = dec_cache.get(oid, set())
                    shared_gov = c_gov & o_gov

                    if old.issue_number < card.issue_number and shared_gov and 0.52 <= cos < 0.88:
                        overlap_earlier.append((len(shared_gov), cos, oid))

                    # Step C eligibility: share >= 1 GOVERNS OR cos >= 0.68, never across REJECTS_DECOY only
                    decoy_conflict = bool((c_dec & o_gov) or (o_dec & c_gov)) and not shared_gov
                    if not decoy_conflict and (shared_gov or cos >= 0.68):
                        share_candidates.append((1 if shared_gov else 0, cos, oid))

                if overlap_earlier and card.outcome_grade == "GOLD_SUBMIT":
                    overlap_earlier.sort(key=lambda x: (-x[0], -x[1], x[2]))
                    top_olds = overlap_earlier[:3]
                    dream_candidates.append(
                        (
                            top_olds[0][0],
                            top_olds[0][1],
                            card.issue_number,
                            card.card_id,
                            [x[2] for x in top_olds],
                        )
                    )

                # Step C — Cross-Episode Positive Graph Linking (SHARES_MECHANISM)
                share_candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
                cnode = f"card:{card.card_id}"
                for _, cos_val, oid in share_candidates[:3]:
                    onode = f"card:{oid}"
                    w = max(0.35, min(1.0, float(cos_val)))
                    graph.add_edge(cnode, onode, key="SHARES_MECHANISM", weight=w)
                    graph.add_edge(onode, cnode, key="SHARES_MECHANISM", weight=w)

        # Step 4 — Bounded Chronological Dreaming LLM Pass (<= CGAM_MAX_DREAM_CALLS)
        max_dream = _env_max_dream_calls()
        if dream_candidates and max_dream > 0:
            dream_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
            for _, cos_pair, _, new_cid, old_cids in dream_candidates[:max_dream]:
                new_card = cards_map.get(new_cid)
                if new_card is None or new_card.status != "active":
                    continue
                active_olds = [
                    cards_map[oid]
                    for oid in old_cids
                    if oid in cards_map and cards_map[oid].status == "active"
                ]
                if not active_olds:
                    continue
                self._run_dream_cluster(
                    new_card=new_card,
                    old_cards=active_olds,
                    graph=graph,
                    scope=scope,
                    repo_is_testbed=repo_is_testbed,
                    fallback_cos=cos_pair,
                )

        self._finalize_indices(st)

    def _run_dream_cluster(
        self,
        *,
        new_card: MechanismCard,
        old_cards: Sequence[MechanismCard],
        graph: nx.MultiDiGraph,
        scope: MemoryScope,
        repo_is_testbed: bool,
        fallback_cos: float,
    ) -> None:
        old_lines = []
        for oc in old_cards:
            old_lines.append(
                json.dumps(
                    {
                        "old_card_id": oc.card_id,
                        "issue_number": oc.issue_number,
                        "card_type": oc.card_type,
                        "subsystem_scope": oc.subsystem_scope,
                        "abstract_mechanism": oc.abstract_mechanism,
                        "counterfactual_guard": oc.counterfactual_guard,
                        "verified_test_cmd": oc.verified_test_cmd,
                    },
                    ensure_ascii=False,
                )
            )
        new_blob = json.dumps(
            {
                "new_card_id": new_card.card_id,
                "issue_number": new_card.issue_number,
                "card_type": new_card.card_type,
                "subsystem_scope": new_card.subsystem_scope,
                "abstract_mechanism": new_card.abstract_mechanism,
                "counterfactual_guard": new_card.counterfactual_guard,
                "verified_test_cmd": new_card.verified_test_cmd,
            },
            ensure_ascii=False,
        )
        user_prompt = (
            f"Repo: {scope.repo} ({scope.language})\n"
            f"NEW CARD:\n{new_blob}\n\n"
            f"OLDER CARDS:\n" + "\n".join(old_lines)
        )
        parsed = self._call_llm_json(
            system_prompt=_DREAM_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=_DREAM_MAX_TOKENS,
        )
        if not parsed or not isinstance(parsed.get("decisions"), list):
            return

        old_by_id = {oc.card_id: oc for oc in old_cards}
        reembed_needed = False
        decisions = sorted(
            [d for d in parsed["decisions"] if isinstance(d, dict)],
            key=lambda d: str(d.get("old_card_id") or ""),
        )
        for dec in decisions:
            oid = str(dec.get("old_card_id") or "").strip()
            action = str(dec.get("action") or "COMPLEMENT").strip().upper()
            old = old_by_id.get(oid)
            if old is None or old.status != "active":
                continue

            c_new = f"card:{new_card.card_id}"
            c_old = f"card:{old.card_id}"

            if action == "SUPERSEDE":
                old.status = "superseded"
                old.superseded_by = new_card.card_id
                graph.add_edge(c_new, c_old, key="SUPERSEDES")
                self._remove_shares_edges(graph, old.card_id)
            elif action == "EVOLVE_MERGE":
                u_mech = self._sanitize_card_text(
                    str(dec.get("unified_mechanism") or ""),
                    max_len=260,
                    repo_is_testbed=repo_is_testbed,
                )
                u_guard = (
                    self._sanitize_card_text(
                        str(dec.get("unified_guard") or ""),
                        max_len=180,
                        repo_is_testbed=repo_is_testbed,
                    )
                    if self.use_causal
                    else ""
                )
                if len(u_mech) >= 12:
                    new_card.abstract_mechanism = u_mech
                if u_guard:
                    new_card.counterfactual_guard = u_guard
                new_card.support_count += old.support_count
                for iss in old.merged_issues:
                    if iss not in new_card.merged_issues:
                        new_card.merged_issues.append(iss)
                new_card.is_promoted_invariant = True
                new_card.confidence = min(1.0, max(new_card.confidence, old.confidence) + 0.08)
                new_card.merged_from.append(old.card_id)
                new_card.subsystem_scope = list(
                    dict.fromkeys(new_card.subsystem_scope + old.subsystem_scope)
                )[:5]
                if self.use_causal:
                    scope_low = {s.lower() for s in new_card.subsystem_scope}
                    new_card.decoy_boundaries = [
                        d
                        for d in dict.fromkeys(new_card.decoy_boundaries + old.decoy_boundaries)
                        if d.lower() not in scope_low
                    ][:3]
                new_card.keywords = list(dict.fromkeys(new_card.keywords + old.keywords))[:8]
                if not new_card.verified_test_cmd and old.verified_test_cmd:
                    new_card.verified_test_cmd = old.verified_test_cmd
                self._attach_card_to_graph(graph, new_card, repo_is_testbed=repo_is_testbed)
                old.status = "merged"
                old.superseded_by = new_card.card_id
                self._remove_shares_edges(graph, old.card_id)
                reembed_needed = True
            else:
                # COMPLEMENT: reinforce SHARES_MECHANISM edge
                cos_val = (
                    float(np.dot(new_card.vec, old.vec))
                    if (new_card.vec is not None and old.vec is not None)
                    else fallback_cos
                )
                w = max(0.60, min(1.0, cos_val))
                graph.add_edge(c_new, c_old, key="SHARES_MECHANISM", weight=w)
                graph.add_edge(c_old, c_new, key="SHARES_MECHANISM", weight=w)

        if reembed_needed:
            new_card.vec = _embed_one(self._card_embed_text(new_card))

    def _finalize_indices(self, st: Dict[str, Any]) -> None:
        cards_map: Dict[str, MechanismCard] = st["cards"]
        if self.use_consolidate:
            active_cards = sorted(
                (c for c in cards_map.values() if c.status == "active"),
                key=lambda c: (c.issue_number, c.card_id),
            )
        else:
            active_cards = [c for c in cards_map.values() if c.status == "active"]

        st["active_ids"] = [c.card_id for c in active_cards]
        if active_cards:
            missing_vecs = [c for c in active_cards if c.vec is None]
            if missing_vecs:
                vecs = _embed_texts([self._card_embed_text(c) for c in missing_vecs])
                for c, v in zip(missing_vecs, vecs):
                    c.vec = v
            st["vec_matrix"] = np.vstack([c.vec for c in active_cards]).astype(np.float32)
            bm25_docs = [
                _code_tokenize(self._card_bm25_text(c), drop_stopwords=self.use_hygiene)
                for c in active_cards
            ]
            st["bm25"] = _BM25Index(bm25_docs)
        else:
            st["vec_matrix"] = None
            st["bm25"] = None
        st["dirty"] = False

    # ------------------------------------------------------------------
    # Synchronous Drain (Refinement 1: Scoped ThreadPool -> Chronological Sort -> Dreaming)
    # ------------------------------------------------------------------
    def _drain_pending(self, st: Dict[str, Any], scope: MemoryScope) -> None:
        if not st["pending_raw"] and not st["dirty"]:
            return
        raw_items: List[PendingRawSession] = list(st["pending_raw"])
        st["pending_raw"] = []
        if not raw_items:
            if st["dirty"]:
                self._finalize_indices(st)
            return

        # 1. Synchronous Parallel Stateless Phase-1 Extraction (scoped pool, zero lingering threads)
        _, _, _, concurrency, _, _ = _env_llm_config()
        if len(raw_items) <= 1 or concurrency <= 1:
            new_bundles = [self._extract_bundle(item) for item in raw_items]
        else:
            max_w = min(concurrency, len(raw_items))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                new_bundles = list(pool.map(self._extract_bundle, raw_items))

        # 2. Sort newly extracted bundles deterministically before batch-embedding & consolidation
        if self.use_consolidate:
            new_bundles.sort(key=lambda b: (b.issue_number, b.session_id))
        else:
            new_bundles.sort(key=lambda b: b.arrival_idx)

        # Batch-embed all newly extracted cards on CPU
        new_cards = [c for b in new_bundles for c in b.cards]
        if new_cards:
            vecs = _embed_texts([self._card_embed_text(c) for c in new_cards])
            for c, v in zip(new_cards, vecs):
                c.vec = v

        # Save immutable bundle snapshots for chronological replay if an interleaved out-of-order add arrives
        st["drained_bundles"].extend(self._clone_bundle(b) for b in new_bundles)

        if self.use_consolidate:
            min_new_key = min((b.issue_number, b.session_id) for b in new_bundles)
            drained_max_key = st["drained_max_key"]
            if drained_max_key is not None and min_new_key < drained_max_key:
                # Out-of-order late arrival after an earlier search(): replay chronologically
                st["cards"] = {}
                st["graph"] = nx.MultiDiGraph()
                st["workspace_obs"] = []
                replay = sorted(
                    (self._clone_bundle(b) for b in st["drained_bundles"]),
                    key=lambda b: (b.issue_number, b.session_id),
                )
                self._consolidate_bundles(st, replay, scope=scope)
                st["drained_max_key"] = max((b.issue_number, b.session_id) for b in replay)
            else:
                self._consolidate_bundles(st, new_bundles, scope=scope)
                max_new_key = max((b.issue_number, b.session_id) for b in new_bundles)
                st["drained_max_key"] = (
                    max_new_key if drained_max_key is None else max(drained_max_key, max_new_key)
                )
        else:
            self._consolidate_bundles(st, new_bundles, scope=scope)

    # ------------------------------------------------------------------
    # Stage-2 CST-SWA Retrieval & Rendering (§8 + Refinements 2 & 3)
    # ------------------------------------------------------------------
    def _render_swa(self, tier_a: Dict[str, str]) -> RetrievedMemory:
        """Render Soft Workspace Abstention (k=0, strictly <= 185 chars, non-empty)."""
        base_tier_a = tier_a.get("rendered_text") or _NEUTRAL_WORKSPACE_LINE
        canonical_root = tier_a.get("canonical_root") or ""
        test_workdir = tier_a.get("test_workdir") or ""
        runner_template = tier_a.get("runner_template") or ""
        source_sid = tier_a.get("source_session_id") or None

        if len(base_tier_a) + 1 + len(_SWA_CUE_FULL) <= _SWA_MAX_CHARS:
            content = f"{base_tier_a}\n{_SWA_CUE_FULL}"
        elif len(base_tier_a) + 1 + len(_SWA_CUE_COMPACT) <= _SWA_MAX_CHARS:
            content = f"{base_tier_a}\n{_SWA_CUE_COMPACT}"
        else:
            budget_a = _SWA_MAX_CHARS - 1 - len(_SWA_CUE_COMPACT)
            trimmed_a = _trim_tier_a_to_budget(
                canonical_root=canonical_root,
                test_workdir=test_workdir,
                runner_template=runner_template,
                use_hygiene=self.use_hygiene,
                max_chars=budget_a,
            )
            content = f"{trimmed_a}\n{_SWA_CUE_COMPACT}"

        if len(content) > _SWA_MAX_CHARS:
            content = content[:_SWA_MAX_CHARS]

        return RetrievedMemory(
            id=f"cgam:swa:{source_sid or 'workspace'}",
            content=content,
            score=0.10,
            source_session_id=source_sid,
            metadata={
                "abstained": True,
                "k_cards": 0,
                "canonical_root": canonical_root,
                "ablate_mode": self.ablate_mode,
            },
        )

    def _format_card_block(
        self,
        idx: int,
        card: MechanismCard,
        *,
        grade: str,
        use_test_cmd: bool,
    ) -> str:
        header = f"{idx}. [{card.card_type.upper()} | #{card.issue_number} | {grade}]"
        if card.subsystem_scope:
            header += f" Scope: {', '.join(card.subsystem_scope)}"
        lines = [header, f"   Mechanism: {card.abstract_mechanism}"]
        if self.use_causal and (card.counterfactual_guard or card.decoy_boundaries):
            g_line = f"   Guardrail: {card.counterfactual_guard}" if card.counterfactual_guard else "   Guardrail:"
            if card.decoy_boundaries:
                g_line += f" (Avoid: {', '.join(card.decoy_boundaries)})"
            lines.append(g_line.rstrip())
        if use_test_cmd and card.verified_test_cmd:
            lines.append(f"   Test Hint: {card.verified_test_cmd}")
        return "\n".join(lines)

    def _judge_candidates(
        self,
        *,
        q_clean: str,
        candidates: Sequence[Tuple[MechanismCard, Dict[str, float]]],
        scope: MemoryScope,
    ) -> Dict[str, Tuple[str, bool]]:
        """Stage-2b 1-call Transferability Judge with deterministic calibration fallback."""
        compact_cards = []
        for card, sig in candidates:
            entry: Dict[str, Any] = {
                "card_id": card.card_id,
                "card_type": card.card_type,
                "issue_number": card.issue_number,
                "outcome_grade": card.outcome_grade,
                "subsystem_scope": card.subsystem_scope,
                "abstract_mechanism": card.abstract_mechanism,
                "verified_test_cmd": card.verified_test_cmd,
                "ent_overlap": round(sig["s_ent"], 3),
                "sem_sim": round(sig["s_sem"], 3),
            }
            if self.use_causal:
                entry["decoy_boundaries"] = card.decoy_boundaries
                entry["counterfactual_guard"] = card.counterfactual_guard
            compact_cards.append(entry)

        user_prompt = (
            f"Repo: {scope.repo} ({scope.language})\n"
            f"Target Issue (boilerplate stripped):\n{q_clean[:1800]}\n\n"
            f"Candidate Historical Cards:\n"
            f"{json.dumps(compact_cards, ensure_ascii=False)}"
        )

        parsed = self._call_llm_json(
            system_prompt=_JUDGE_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=_JUDGE_MAX_TOKENS,
        )

        valid_grades = {"HIGH", "MEDIUM", "LOW", "DISTRACTOR"}
        results: Dict[str, Tuple[str, bool]] = {}
        if parsed and isinstance(parsed.get("cards"), list):
            for item in parsed["cards"]:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("card_id") or "").strip()
                grade = str(item.get("grade") or "").strip().upper()
                use_cmd = bool(item.get("use_test_cmd", False))
                # Refinement 3: strictly ignore any transfer_rationale or free-text keys!
                if cid and grade in valid_grades:
                    results[cid] = (grade, use_cmd)

        if results:
            return results

        # Deterministic calibration fallback (§8.3.3)
        for card, sig in candidates:
            s_ent = sig["s_ent"]
            s_sem = sig["s_sem"]
            s_bm25 = sig["s_bm25"]
            if (s_ent >= 0.20 and s_sem >= 0.48) or (s_sem >= 0.65 and s_bm25 >= 0.35):
                grade = "HIGH"
            elif (s_ent >= 0.12 and s_sem >= 0.38) or (s_sem >= 0.52 and s_bm25 >= 0.30):
                grade = "MEDIUM"
            elif s_sem >= 0.40:
                grade = "LOW"
            else:
                grade = "DISTRACTOR"
            results[card.card_id] = (grade, s_ent >= 0.20)
        return results

    def search(self, query: str, *, scope: MemoryScope, top_k: int) -> List[RetrievedMemory]:
        if top_k <= 0:
            return []
        st = self._stores.get(scope.user_id)
        if st is None or st["sessions_count"] == 0:
            return []

        # Synchronous parallel Phase-1 extraction + chronological dreaming drain
        self._drain_pending(st, scope)

        tier_a = st["tier_a_prior"]
        active_ids: List[str] = st["active_ids"]
        if not active_ids or st["vec_matrix"] is None:
            return [self._render_swa(tier_a)]

        cards_map: Dict[str, MechanismCard] = st["cards"]
        graph: nx.MultiDiGraph = st["graph"]
        repo_short = (scope.repo.split("/")[-1] if scope.repo else "").lower()
        repo_is_testbed = scope.repo_dirname.lower() == "testbed" or repo_short == "testbed"

        # Stage-2a Query Cleaning & Code Anchors (§8.1)
        q_clean = _strip_boilerplate(query or "")
        q_anchors = _extract_code_anchors(
            q_clean, use_hygiene=self.use_hygiene, repo_is_testbed=repo_is_testbed
        )
        # Also include clean domain keywords (weight 0.8); align BM25 query stopword handling with doc index
        q_toks = _code_tokenize(q_clean, drop_stopwords=True)
        for tok in q_toks:
            if len(tok) >= 3 and tok not in q_anchors:
                q_anchors[tok] = 0.8
        bm25_q_toks = _code_tokenize(q_clean, drop_stopwords=self.use_hygiene)

        q_vec = _embed_one(q_clean[:2500] if q_clean else "empty")
        sem_arr = np.clip(st["vec_matrix"] @ q_vec, 0.0, 1.0)
        bm25_scores = st["bm25"].score_all(bm25_q_toks) if st["bm25"] is not None else [0.0] * len(active_ids)

        q_total_w = sum(q_anchors.values())
        ent_denom = max(1.0, q_total_w * 0.5 + 1.5)

        r0_by_id: Dict[str, float] = {}
        signals_by_id: Dict[str, Dict[str, float]] = {}

        for idx, cid in enumerate(active_ids):
            card = cards_map[cid]
            s_sem = float(sem_arr[idx])
            s_bm25 = float(bm25_scores[idx])

            c_gov = self._card_governed_entities(card, repo_is_testbed=repo_is_testbed)
            c_dec = self._card_decoy_entities(card, repo_is_testbed=repo_is_testbed) - c_gov

            # Include card keywords in governed lookup at keyword weight
            c_gov_with_kw = set(c_gov)
            for kw in card.keywords:
                c_gov_with_kw.update(
                    _expand_entity_keys(kw, use_hygiene=self.use_hygiene, repo_is_testbed=repo_is_testbed)
                )

            hit_w = sum(w for ek, w in q_anchors.items() if ek in c_gov)
            # Small bonus if only keyword matches (weight capped at 0.8)
            kw_hit_w = sum(
                min(0.8, w) for ek, w in q_anchors.items() if ek not in c_gov and ek in c_gov_with_kw
            )
            s_ent = min(1.0, (hit_w + 0.5 * kw_hit_w) / ent_denom) if q_anchors else 0.0

            decoy_hit = bool(c_dec and any(ek in c_dec and ek not in c_gov for ek in q_anchors))
            decoy_pen = 0.12 if (decoy_hit and card.card_type != "counterfactual_pitfall") else 0.0

            r0 = max(0.0, 0.45 * s_sem + 0.30 * s_bm25 + 0.25 * s_ent - decoy_pen)
            r0_by_id[cid] = r0
            signals_by_id[cid] = {
                "s_sem": s_sem,
                "s_bm25": s_bm25,
                "s_ent": s_ent,
                "decoy_pen": decoy_pen,
                "r0": r0,
                "s_graph": 0.0,
                "score_2a": 0.0,
            }

        # Positive-only 1-hop graph propagation across SHARES_MECHANISM (disabled under no_consolidate)
        if self.use_consolidate and len(active_ids) > 1:
            top3_seeds = sorted(active_ids, key=lambda cid: (-r0_by_id[cid], cid))[:3]
            for seed_cid in top3_seeds:
                seed_r0 = r0_by_id[seed_cid]
                if seed_r0 <= 0.0:
                    continue
                snode = f"card:{seed_cid}"
                if not graph.has_node(snode):
                    continue
                for _, nbr_node, edge_key, edata in graph.out_edges(snode, keys=True, data=True):
                    if edge_key != "SHARES_MECHANISM" or not nbr_node.startswith("card:"):
                        continue
                    nbr_cid = nbr_node[5:]
                    if nbr_cid in signals_by_id and nbr_cid != seed_cid:
                        prop = seed_r0 * float(edata.get("weight", 0.35))
                        if prop > signals_by_id[nbr_cid]["s_graph"]:
                            signals_by_id[nbr_cid]["s_graph"] = prop

        min_iss = st["min_issue_num"] if st["min_issue_num"] is not None else 0
        max_iss = st["max_issue_num"] if st["max_issue_num"] is not None else min_iss
        span = max(1, max_iss - min_iss)

        ranked_ids: List[str] = []
        for cid in active_ids:
            card = cards_map[cid]
            sig = signals_by_id[cid]
            conf_mult = (
                1.0
                if card.outcome_grade == "GOLD_SUBMIT"
                else (0.82 if card.outcome_grade == "SUBMIT_NO_POST_TEST" else 0.30)
            )
            recency = (card.issue_number - min_iss) / span
            score_2a = (
                conf_mult
                * (
                    0.40 * sig["s_sem"]
                    + 0.25 * sig["s_bm25"]
                    + 0.25 * sig["s_ent"]
                    + 0.10 * sig["s_graph"]
                )
                - sig["decoy_pen"]
                + (0.03 if card.is_promoted_invariant else 0.0)
                + 0.02 * recency
            )
            sig["score_2a"] = max(0.01, float(score_2a))
            ranked_ids.append(cid)

        ranked_ids.sort(key=lambda cid: (-signals_by_id[cid]["score_2a"], cid))

        # Select top M <= 8 diverse candidates (max 2 cards per session_id)
        slate: List[Tuple[MechanismCard, Dict[str, float]]] = []
        per_session: Counter[str] = Counter()
        for cid in ranked_ids:
            card = cards_map[cid]
            if per_session[card.session_id] >= 2:
                continue
            per_session[card.session_id] += 1
            slate.append((card, signals_by_id[cid]))
            if len(slate) >= 8:
                break

        if not slate:
            return [self._render_swa(tier_a)]

        # Stage-2b Transferability Gate (CST-SWA)
        selected: List[Tuple[MechanismCard, str, bool, float]] = []
        if not self.use_abstain:
            # CGAM_ABLATE=no_abstain: unconditionally inject Tier A + top-3 Stage-2a cards
            for pos, (card, sig) in enumerate(slate[:3]):
                g = "HIGH" if pos == 0 else "MEDIUM"
                selected.append((card, g, bool(card.verified_test_cmd), sig["score_2a"]))
            char_cap = _SELECTIVE_HIGH_MAX_CHARS
        else:
            # Deterministic Fast Pre-Gate (zero LLM cost on obvious misses)
            top1_sig = slate[0][1]
            if top1_sig["s_sem"] < 0.28 and top1_sig["s_ent"] == 0.0 and top1_sig["s_bm25"] < 0.25:
                return [self._render_swa(tier_a)]

            verdicts = self._judge_candidates(q_clean=q_clean, candidates=slate, scope=scope)
            retained: List[Tuple[MechanismCard, str, bool, float]] = []
            for card, sig in slate:
                grade, use_cmd = verdicts.get(card.card_id, ("DISTRACTOR", False))
                if grade not in ("HIGH", "MEDIUM"):
                    continue
                if card.outcome_grade == "QUARANTINED_INCOMPLETE" and not (
                    card.card_type == "counterfactual_pitfall" and grade == "HIGH"
                ):
                    continue
                retained.append((card, grade, use_cmd and bool(card.verified_test_cmd), sig["score_2a"]))

            if not retained:
                return [self._render_swa(tier_a)]

            grade_rank = {"HIGH": 2, "MEDIUM": 1}
            retained.sort(key=lambda x: (-grade_rank[x[1]], -x[3], x[0].card_id))

            highs = [r for r in retained if r[1] == "HIGH"]
            meds = [r for r in retained if r[1] == "MEDIUM"]
            if highs:
                selected = highs[:3]
                if len(selected) < 3 and meds:
                    selected.append(meds[0])
                char_cap = _SELECTIVE_HIGH_MAX_CHARS
            else:
                selected = meds[:2]
                char_cap = _SELECTIVE_MED_MAX_CHARS

        # Guarantee monotonically descending scores aligned with (grade_rank, score_2a)
        def _emitted_score(grade: str, raw_2a: float) -> float:
            clamped = max(0.02, min(1.0, raw_2a))
            if grade == "HIGH":
                return round(0.50 + 0.50 * clamped, 6)
            return round(max(0.01, 0.49 * clamped), 6)

        tier_a_text = tier_a.get("rendered_text") or _NEUTRAL_WORKSPACE_LINE
        guidance_hdr = (
            "[Prior Guidance — non-prescriptive; verify current codebase boundaries before patching]"
        )

        # Case top_k == 1 (VibeMemBench default): pack Tier A + k cards into 1 RetrievedMemory <= char_cap
        if top_k == 1:
            kept = list(selected)
            rendered_final = ""
            while kept:
                blocks = [
                    self._format_card_block(i + 1, c, grade=g, use_test_cmd=uc)
                    for i, (c, g, uc, _) in enumerate(kept)
                ]
                cand = f"{tier_a_text}\n{guidance_hdr}\n" + "\n".join(blocks)
                if len(cand) <= char_cap:
                    rendered_final = cand
                    break
                if len(kept) > 1:
                    kept.pop()  # Drop lowest-ranked card [3] -> [2] cleanly on card boundary
                else:
                    # Single card still over cap: trim cleanly
                    rendered_final = cand[: char_cap - 3].rstrip() + "..."
                    break

            top_card, top_grade, _, top_s2a = kept[0]
            return [
                RetrievedMemory(
                    id=f"cgam:sel:{top_card.card_id}",
                    content=rendered_final,
                    score=_emitted_score(top_grade, top_s2a),
                    source_session_id=top_card.session_id,
                    metadata={
                        "abstained": False,
                        "k_cards": len(kept),
                        "canonical_root": tier_a.get("canonical_root") or "",
                        "ablate_mode": self.ablate_mode,
                        "card_ids": [c.card_id for c, _, _, _ in kept],
                        "grades": [g for _, g, _, _ in kept],
                        "source_issues": [c.issue_number for c, _, _, _ in kept],
                    },
                )
            ]

        # Case top_k > 1: emit up to top_k descending RetrievedMemory items
        scored_selected = [
            (_emitted_score(grade, s2a), card.card_id, card, grade, use_cmd)
            for card, grade, use_cmd, s2a in selected
        ]
        scored_selected.sort(key=lambda item: (-item[0], item[1]))
        top_items = scored_selected[:top_k]

        results: List[RetrievedMemory] = []
        for idx, (em_score, _cid, card, grade, use_cmd) in enumerate(top_items):
            card_txt = self._format_card_block(idx + 1, card, grade=grade, use_test_cmd=use_cmd)
            if idx == 0:
                content = f"{tier_a_text}\n{guidance_hdr}\n{card_txt}"
            else:
                content = card_txt
            if len(content) > char_cap:
                content = content[: char_cap - 3].rstrip() + "..."
            results.append(
                RetrievedMemory(
                    id=f"cgam:card:{card.card_id}",
                    content=content,
                    score=em_score,
                    source_session_id=card.session_id,
                    metadata={
                        "abstained": False,
                        "k_cards": len(top_items),
                        "card_grade": grade,
                        "card_type": card.card_type,
                        "canonical_root": tier_a.get("canonical_root") or "",
                        "ablate_mode": self.ablate_mode,
                        "issue_number": card.issue_number,
                    },
                )
            )

        return results


MEMORY_SYSTEM = CGAMMemorySystem

__all__ = [
    "CGAMMemorySystem",
    "MEMORY_SYSTEM",
    "PairedStep",
    "WorkspaceObservation",
    "MechanismCard",
    "ExtractedSessionBundle",
    "PendingRawSession",
]
