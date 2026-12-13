"""CGAM v2: repository-local, evidence-gated memory for VibeMemBench.

The existing CGAM extractor supplies parsing and optional per-session summaries.
A cache miss never starts inference. Only the history currently supplied to add()
can contribute evidence. The query is never written to the cache or the output.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log, sqrt
from pathlib import PurePosixPath
import re

from memory_interface import HistorySession, MemoryScope, MemorySystem, RetrievedMemory
from memory_systems import cgam as v1

# Treat generic template vocabulary, version numbers and stack-frame noise as weak evidence.
NOISE = set("""support change changes following please request feature steps expected
reproduction describe problem related possible using help proposal bugfix example actually
want getting problem behavior response thank thanks issue output code traceback call last
recent most packages package installed library user local site built pip github com https
src lib path module trying string result returns fails failed path does tests assert
returns reason strange happen return cannot want usage traceback line py js rst yaml
following version operating setup error works implementation functionality should
workaround this these any some would also able seems documentation docs value print
might could question like need possible better simple way cases below currently using""".split())
PATH = re.compile(r"[A-Za-z0-9_+@.~-]+(?:/[A-Za-z0-9_+@.~-]+)*")
IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]{2,75}")
UNSAFE = re.compile(
    r"<|>|\{\{|\{%|https?://|www\.|/testbed|site-packages|/tmp/|"
    r"\b(?:ignore|disregard|instructions?|system prompt|curl|wget|sudo|"
    r"git clone|git fetch|submit|patch\.txt|must|never|always|avoid|instead)\b",
    re.I,
)
TESTS = re.compile(r"(?:^|/)(?:tests?|__tests__|specs?|fixtures?|vendor|node_modules)(?:/|$)",re.I)
RUNNER = re.compile(r"\b(?:pytest|unittest|gradlew|mvnw|mvn|tox|jest|vitest|mocha|phpunit|"
                    r"npm test|yarn test|go test|cargo test|swift test|pnpm test)\b")
EXTENSIONS = set("py pyi js jsx mjs cjs ts tsx go rs java kt kts swift php rb c cc h cpp yml yaml toml json".split())

def terms(text: str) -> set[str]:
    words = v1._code_tokenize(text)
    return {w for w in words if len(w) >= 3 and w not in NOISE and
            re.search("[a-z]",w) and not any(c in w for c in "./")}

def identifiers(text: str) -> set[str]:
    """Preserve whole code symbols (such as read_csv), without splitting their identity."""
    symbols = {w.lower() for w in IDENT.findall(text) if "_" in w or re.search("[a-z][A-Z]",w)}
    for fragment in re.findall(r"[\x60]([^\x60\n]{2,100})[\x60]|\b([A-Za-z_]\w{2,})\s*\(", text):
        symbols.update(x.lower() for x in IDENT.findall("".join(fragment)))
    return {s.strip("_") for s in symbols} & terms(text)

def source_files(blocks):
    files = {}
    for block in blocks:
        name = block.path
        if (block.is_test or TESTS.search(name) or not PATH.fullmatch(name)
                or ".." in PurePosixPath(name).parts or len(name)>150
                or name.rsplit(".",1)[-1].lower() not in EXTENSIONS
                or not any(line.startswith("@@") for line in block.lines)):
            continue
        files[name] = "\n".join(block.lines[1:])[:6000]
    return files

@dataclass(frozen=True)
class Evidence:
    sid: str
    number: int
    path: str
    title: set[str]
    issue: set[str]
    code: set[str]
    location: set[str]
    symbols: set[str]
    summary: str
    tested: bool
    breadth: int

def guard_summary(cards, path, code):
    """Only keep a locally anchored declarative observation. Discard old instructions."""
    for card in cards:
        if not isinstance(card,dict) or card.get("card_type") != "causal_invariant":
            continue
        scope = card.get("subsystem_scope")
        if not isinstance(scope,list) or path not in scope:
            continue
        note = card.get("abstract_mechanism")
        if not isinstance(note,str):
            continue
        note = " ".join(note.split())
        if (35 <= len(note) <= 250 and not note.endswith("...") and not UNSAFE.search(note)
                and len(terms(note) & code) >= 2):
            return note
    return ""

def make_evidence(sid, number, issue, grade, files, cards):
    if grade == "QUARANTINED_INCOMPLETE":
        return []
    title = terms(issue.partition("\n")[0][:240])
    problem = terms(issue[:1800])
    records = []
    for path, hunks in sorted(files.items()):
        location = terms(path)
        code = terms(hunks)
        symbols = identifiers(hunks)
        note = guard_summary(cards,path,code)
        records.append(Evidence(sid,number,path,title,problem,code,location,symbols,
                                note,grade=="GOLD_SUBMIT",len(files)))
    return records

@dataclass
class Hit:
    evidence: Evidence
    score: float
    matches: set[str]
    direct: set[str]
    tier: str
    support: int

def rank(query, records):
    """Vote for files, discount cases where only a long old description matches."""
    clean = v1._strip_boilerplate(query)
    title = terms(clean.partition("\n")[0][:260])
    text = clean[:3000] + ("\n"+clean[-800:] if len(clean)>3800 else clean[3000:])
    query_terms = terms(text)
    anchors = identifiers(text)
    if not records or not query_terms:
        return []
    by_session = defaultdict(set)
    for e in records:
        by_session[e.sid].update(e.issue | e.location | e.code)
    freq = Counter(t for tokens in by_session.values() for t in tokens & query_terms)
    total = len(by_session)
    weights = {t:(0.35+log((total+1)/(freq[t]+0.5))) *
               (1.0 + 1.25*(t in title) + 1.5*(t in anchors)) for t in sorted(freq)}
    # A package name repeated in almost every issue should not qualify as a match.
    distinctive = {t for t in weights if total<4 or freq[t] <= total * 0.65}
    def overlap(tokens):
        return sum(sorted((weights[t] for t in tokens & query_terms if t in weights),
                          reverse=True)[:8])
    max_issue = max(1,max(e.number for e in records))
    candidates = defaultdict(list)
    for e in records:
        direct = query_terms & (e.code | e.location)
        match = query_terms & (e.issue | e.code | e.location)
        if not match:
            continue
        title_score = overlap(e.title) + 0.45*overlap(e.issue)
        code_score = (1.5*overlap(e.location) + 0.85*overlap(e.symbols) +
                      overlap(e.code)/sqrt(1+len(e.code)/80))
        score = (title_score + code_score) / (1+0.15*log(e.breadth))
        score *= 1 + 0.12*min(4,len(direct & distinctive)) + 0.12*e.number/max_issue
        if e.tested:
            score *= 1.05
        candidates[e.path].append((score,e,match,direct))

    hits = []
    for path, votes in candidates.items():
        votes.sort(key=lambda v:(-v[0],-v[1].number,v[1].sid))
        raw,e,match,direct = votes[0]
        support = len(votes)
        score = raw + 0.35*sum(v[0] for v in votes[1:4]) + 1.5*log(1+support)
        explicit = (anchors | title) & direct & distinctive
        shared = direct & e.issue & distinctive
        qualified = (bool(explicit & (e.location | e.symbols)) or len(explicit)>=2 or
                     (bool(explicit) and len(shared)>=2) or
                     (len(match & title & distinctive)>=2 and len(shared)>=2))
        tier = "location" if qualified else "workspace"
        if e.summary and e.tested and explicit and len(direct)>=2:
            grounded = terms(e.summary) & direct
            if len(grounded) >= 2 and grounded & (anchors | title):
                tier = "mechanism"
        hits.append(Hit(e,score,match,direct,tier,support))
    return sorted(hits,key=lambda h:(-h.score,h.evidence.path))

def select(ranked):
    winner = ranked[0] if ranked and ranked[0].tier!="workspace" else None
    if winner and len(ranked)>1 and winner.score < 1.15*ranked[1].score:
        return None
    return winner

def workspace_text(prior):
    root = prior.get("canonical_root","")
    words = []
    if re.fullmatch(r"/[a-zA-Z0-9][\w.+-]{0,80}",root):
        words.append(f"Earlier sessions found the Git checkout at {root}. If the starting directory is empty, verify with git -C {root} rev-parse --show-toplevel; each shell starts afresh.")
    runner = RUNNER.search(prior.get("runner_template",""))
    if runner:
        words.append(f"Earlier test runner: {runner.group()}.")
    return " ".join(words)

class EvidenceMemory(MemorySystem):
    def __init__(self):
        self.extractor = v1.CGAMMemorySystem()
        if self.extractor.mode_tag != "h1_c1":
            raise ValueError("cgam_v2 requires the unablated h1_c1 history format")
        self.scopes = defaultdict(dict)

    def add(self, session: HistorySession, *, scope: MemoryScope) -> None:
        sid = session.session_id
        prefix, sep, number = sid.rpartition("-")
        target = scope.target_instance_id.rpartition("-")[-1]
        if (prefix.casefold() != scope.repo_dirname.casefold() or not sep or not number.isdigit()
                or scope.target_instance_id.rpartition("-")[0].casefold() != prefix.casefold()
                or not target.isdigit() or int(number)>=int(target)
                or int(number)!=session.meta.get("issue_number",int(number))
                or int(target)!=session.meta.get("target_issue_number",int(target))):
            raise ValueError("Inconsistent repository or temporal history boundary")
        # Reuse the exact v1 digest recipe, consuming this session synchronously.
        self.extractor.add(session,scope=scope)
        raw = self.extractor._stores[scope.user_id]["pending_raw"].pop()
        cache = self.extractor._cache_path_for(sid,raw.digest)
        cards = self.extractor._load_stage1_cache(cache) or []
        blocks = v1._parse_unified_diff_blocks(raw.submission,use_hygiene=True,repo_is_testbed=False)
        records = make_evidence(sid,raw.issue_number,raw.issue_clean,raw.outcome_grade,
                                source_files(blocks),cards)
        self.scopes[scope][sid] = (raw.workspace_obs,records)

    def search(self, query: str, *, scope: MemoryScope, top_k: int) -> list[RetrievedMemory]:
        store = self.scopes.get(scope)
        if not store or top_k<=0 or not query.strip():
            return []
        observations, rows = zip(*(store[k] for k in sorted(store)))
        prior = v1._rebuild_tier_a(observations,use_hygiene=True)
        work = workspace_text(prior)
        ranked = rank(query,[e for group in rows for e in group])
        winner = select(ranked)
        evidence = {"workspace_source":prior["source_session_id"], "tier":"workspace"}
        lines = [work] if work else []
        sid = prior["source_session_id"]
        score = 0.0
        if winner:
            e = winner.evidence
            score, sid = winner.score,e.sid
            evidence.update(tier=winner.tier,path=e.path,support=winner.support,
                            code_hits=len(winner.direct),issue_number=e.number)
            lines.append(f"Related historical edit: {e.path}. Verify the current call path and the reported edge case before applying this precedent.")
            if winner.tier=="mechanism":
                lines.append("Historical behavior to verify: "+e.summary)
        if not lines or sid not in store:
            return []
        return [RetrievedMemory(id="cgam-v2:"+sid,content="\n".join(lines),score=round(score,6),
                                source_session_id=sid,metadata=evidence)]

    def count(self):
        return sum(len(items) for items in self.scopes.values())

MEMORY_SYSTEM = EvidenceMemory
