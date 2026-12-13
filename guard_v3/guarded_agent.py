"""Guard v3 for matched Base/CGAM trials on the 65,536-token mini-swe-agent endpoint."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import re

from minisweagent.agents.default import DefaultAgent
from minisweagent.exceptions import FormatError, InterruptAgentFlow

REMINDERS = (
    "Loop check: the same commands produced unchanged results across several rounds. "
    "Use the evidence already collected. Choose a different, narrowly scoped check "
    "that could disprove your current hypothesis, or review the diff if the fix is ready.",
    "Loop check: repetitive commands and unchanged results persist. Stop repeating "
    "this sequence. Reconcile the task with the current diff, address a concrete gap "
    "if one remains, and follow the normal submission protocol when ready.",
)


MISSING_CONTAINER = re.compile(r"Error response from daemon: No such container: ([0-9a-f]{64})")
REVIEW = (
    "Review the diff once against the original issue. Check whether the example's full "
    "observable result matches, whether a sibling code path has the same failure, and "
    "whether the existing API still works. If one concrete risk remains, test it locally "
    "and update the patch only with evidence. Otherwise proceed to normal submission."
)


def shows_local_diff(action, obs):
    extra = obs.get("extra") or {}
    raw = extra.get("raw_output")
    cmd = action.get("command")
    return bool(isinstance(cmd, str) and isinstance(raw, str)
                and action.get("tool_call_id") == obs.get("tool_call_id")
                and extra.get("returncode") == 0 and not extra.get("exception_info")
                and re.search(r"\bgit\s+diff\b|\bcat\s+(?:\./)?patch\.txt\b", cmd)
                and re.search(r"^diff --git a/.* b/.*$", raw, re.M)
                and re.search(r"^@@ -\d+", raw, re.M))


def missing_container_id(observation):
    """Only recognize one complete Docker error, never a fragment of normal output."""
    extra = observation.get("extra") or {}
    raw = extra.get("raw_output")
    code = extra.get("returncode")
    if type(code) is not int or code <= 0 or extra.get("exception_info") or not isinstance(raw, str):
        return None
    match = MISSING_CONTAINER.fullmatch(raw.rstrip("\r\n"))
    return match.group(1) if match else None


# Budget is for the local 65,536-token endpoint. Estimates include visible tool
# arguments and wrapper slack. Keep margin for bursts and the completion.
PRESSURE_TOKENS = 48_000
TARGET_TOKENS = 32_000
RETRY_TOKENS = 16_000
KEEP_ROUNDS = 8
ELISION = "\n[Earlier output shortened by the agent. Recheck the relevant range if needed.]\n"


def wire_bytes(msg):
    """mini-swe-agent strips extra before sending a message. Include tool arguments."""
    return len(json.dumps({k:v for k,v in msg.items() if k != "extra" and v is not None},
                          separators=(",", ":"), ensure_ascii=False).encode("utf-8", "replace"))


def estimate(msg):
    # The serialized message already includes role, tool IDs, keys, escaping
    # and wrappers. Add a small chat-template allowance on top of that.
    return 16 + (wire_bytes(msg)*5+17)//18


EDIT = re.compile(r"""(?:\b(?:apply_patch|patch|git\s+apply|tee)\b|\b(?:sed|perl)\s+-\w*i|"""
                  r"""\.write(?:_text|_bytes)?\(|\bopen\([^)]*,\s*['"](?:w|a)|(?:^|\s)>{1,2}\s*[^&/\s])""")
DIFF = re.compile(r"\bgit\s+(?:diff|status)\b|\bcat\s+(?:\./)?patch\.txt\b")
CHECK = re.compile(r"\b(?:pytest|unittest|tox|rspec|phpunit|jest|mocha|nose2)\b|\b(?:npm|go|cargo)\s+test\b")


class ContextGuard:
    """Construct a request-only projection. Never split an assistant/tool round.

    Prefix changes only at compaction or loop recovery boundaries. The original
    episode remains append-only and retains every command, response and receipt.
    """
    def __init__(self):
        self.hidden = set()
        self.clips = {}
        self.notes = {}
        self.events = []
        self.last_checked = -1
        self.estimated = 0
        self._sizes = {}

    def _cost(self, i, msg):
        entry=self._sizes.get(i)
        if entry is None or entry[0] is not msg or entry[1] != msg.get("content"):
            entry=(msg,msg.get("content"),estimate(msg))
            self._sizes[i]=entry
        return entry[2]

    def _render(self, messages, i):
        m=messages[i]
        if i not in self.clips and i not in self.notes:
            return m
        content=m.get("content") or ""
        if i in self.clips:
            n=self.clips[i]
            content=content[:n//2]+ELISION+content[-(n//2):]
        return dict(m,content=content+self.notes.get(i,""))

    def _groups(self, messages):
        # Format-error observations have role user and form a separate round.
        starts=[i for i,m in enumerate(messages) if i>=2 and m.get("role") in {"assistant","user"}]
        return [(a,b) for a,b in zip(starts,starts[1:]+[len(messages)]) if a not in self.hidden]

    def collapse(self, spans):
        """Only complete, proven duplicate action/result rounds from StallGuard."""
        dropped=0
        for start,end in spans:
            if start>=2 and start not in self.hidden:
                self.hidden.update(range(start,end))
                dropped+=1
        return dropped

    def _size(self,messages):
        return 480+sum(self._cost(i,self._render(messages,i)) for i in range(len(messages)) if i not in self.hidden)

    def _compact(self,messages,target,reason):
        groups=self._groups(messages)
        if not groups:
            return
        # Prefer the most recent actual edit, diff, and test to generic reads.
        keep={}
        sizes={}
        for start,end in groups:
            cmd="\n".join(str(a.get("command") or "") for a in
                          (messages[start].get("extra") or {}).get("actions",[]))
            for typ,rx in (("edit",EDIT),("diff",DIFF),("check",CHECK)):
                if rx.search(cmd): keep[typ]=start
            sizes[start]=sum(self._cost(i,self._render(messages,i)) for i in range(start,end))
        before=total=self._size(messages)
        if reason in ("retry","usage"):
            # Dense output can defeat the size heuristic. Always reduce the
            # projected history when the endpoint signals real pressure.
            target=min(target,max(1024,before*2//3))
        pins=set(keep.values())
        recent={s for s,_ in groups[-KEEP_ROUNDS:]}
        def rank(g):
            s=g[0]
            return (3 if s in recent and s in pins else 2 if s in recent else 1 if s in pins else 0,s)
        removed=[]
        latest=groups[-1][0]
        for start,end in sorted(groups[:-1],key=rank):
            if total<=target-360:break
            self.hidden.update(range(start,end))
            removed.append(start)
            total-=sizes[start]
        # A single parallel call can itself return many tens of KB. Shorten
        # only textual tool output, never arguments, IDs, the task or memory.
        clipped=[]
        if total>target-360:
            tools=[i for i in range(latest,len(messages)) if messages[i].get("role")=="tool"
                   and isinstance(messages[i].get("content"),str)]
            for cap in (3000,900,240):
                for i in sorted(tools,key=lambda i: -len(messages[i]["content"])):
                    if total<=target-360:break
                    if len(messages[i]["content"])<=cap+len(ELISION) or self.clips.get(i,10**9)<=cap:continue
                    prior=estimate(self._render(messages,i))
                    self.clips[i]=cap
                    if i not in clipped:clipped.append(i)
                    total+=estimate(self._render(messages,i))-prior
        if removed or clipped:
            # Tell the model what is absent, without inventing file state or
            # incorporating untrusted tool text into a new instruction.
            last=len(messages)-1
            if messages[last].get("role") in ("tool","user") and isinstance(messages[last].get("content"),str):
                self.notes[last]=("\n\n[Context checkpoint] Some earlier rounds are omitted from this view. "
                    "The checkout persists. Use the original issue, latest evidence and actual git diff to "
                    "identify the next unresolved requirement. Re-read only a specific missing detail.")
            self.events.append(dict(reason=reason,removed_rounds=sorted(removed),clipped_tools=clipped,
                kept_anchors={k:v for k,v in keep.items() if v not in self.hidden},before_estimate=before,
                after_estimate=self._size(messages),at=len(messages)))

    @staticmethod
    def _followup(messages):
        if not messages:return None
        decision=(messages[-1].get("extra") or {}).get("progress_guard") or {}
        return decision.get("guidance")

    def view(self,messages,*,emergency=False,use_usage=True):
        if len(messages)<2:return messages
        est=self._size(messages)
        last=next((i for i in range(len(messages)-1,1,-1) if messages[i].get("role")=="assistant"),-1)
        measured=False
        if last>=2 and self.last_checked!=last:
            self.last_checked=last
            usage=((messages[last].get("extra") or {}).get("response") or {}).get("usage") or {}
            prompt=usage.get("prompt_tokens")
            # The server's previous observed size plus a conservative bound
            # for freshly appended actions and observations.
            if use_usage and type(prompt) is int:
                added=sum(wire_bytes(m)+32 for m in messages[last:])
                measured=prompt>=PRESSURE_TOKENS or prompt+added>=55_000
        hint=self._followup(messages)
        if hint:
            est+=estimate({"role":"user","content":"[Automated harness checkpoint] "+hint})
        if emergency or est>=PRESSURE_TOKENS or measured:
            self._compact(messages,RETRY_TOKENS if emergency else TARGET_TOKENS,
                          "retry" if emergency else "usage" if measured else "estimate")
            est=self._size(messages)
        self.estimated=self._size(messages) if hint else est
        if not (self.hidden or self.clips or self.notes or hint):
            return messages
        # A harness intervention is a one-turn control message after a complete
        # tool exchange. It cannot be mistaken for stdout or an executed action.
        view=[deepcopy(self._render(messages,i)) for i in range(len(messages)) if i not in self.hidden]
        if hint:
            note={"role":"user","content":"[Automated harness checkpoint] "+hint}
            view.append(note)
            self.estimated+=estimate(note)
        return view

    def receipt(self,messages,emergency):
        return dict(estimated_tokens=self.estimated,omitted_messages=len(self.hidden),
                    recovery=emergency,compactions=len(self.events),
                    event=(self.events[-1] if self.events and self.events[-1]["at"]==len(messages) else None))


PROBE = re.compile(r"\bpython(?:3(?:\.\d+)?)?\s+(?:-c\b|-\s*<<)")
SEED_LINE = re.compile(r"(?m)^[ \t]*(?:np\.|numpy\.)?random\.seed\(\s*\d+\s*\)[ \t]*$")
COMMENT = re.compile(r"(?m)^[ \t]*#[^\n]*\n")
VARIANT_NOTE = (
    "Several recent probes only varied a random seed or repeated earlier code and "
    "results with different comments. If sampling is useful, check several cases in "
    "one bounded local script with a concrete assertion. Otherwise focus on the "
    "remaining requirement, verify the diff and follow the usual submission protocol."
)


def variants(signatures):
    """Advisory only. Never rewrite the command actually executed or its results."""
    if len(signatures)!=1:
        return None, None
    command, status, output, exception = signatures[0]
    if (status != 0 or exception or not output.strip() or not PROBE.search(command)
            or len(command)<80 or len(command)>8000):
        return None, None
    code=COMMENT.sub("",command)
    canonical=sha256((code+"\0"+output).encode(errors="replace")).digest()
    if not SEED_LINE.search(code):
        return canonical, None
    # Only relax numeric output if the one change in code is the integer seed.
    masked=SEED_LINE.sub("random.seed(_)",code)
    shape=" ".join(re.sub(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?","#",output).split())
    return canonical,sha256((masked+"\0"+shape).encode(errors="replace")).digest()


class LoopGuard:
    """Match complete repeated tool rounds using only in-session observations."""

    def __init__(self):
        self.history = deque(maxlen=9)
        self.rounds = 0
        self.sent = 0
        self.next_allowed = 0

    def observe(self, actions, observations):
        """Return the matched period if a reminder should be attached to this round."""
        self.rounds += 1
        if self.sent >= len(REMINDERS):
            return None
        if not actions or len(actions) != len(observations):
            self.history.clear()
            return None
        signatures = []
        for action, obs in zip(actions, observations):
            extra = obs.get("extra") or {}
            if (not isinstance(action.get("command"), str)
                    or not isinstance(extra.get("raw_output"), str)
                    or "returncode" not in extra
                    or obs.get("role") not in {"tool", "user"}
                    or obs.get("tool_call_id") != action.get("tool_call_id")):
                self.history.clear()
                return None
            signatures.append((action["command"], extra["returncode"],
                               extra["raw_output"], extra.get("exception_info")))
        encoded = json.dumps(signatures, ensure_ascii=True, separators=(",", ":"))
        self.history.append((sha256(encoded.encode("ascii")).digest(),*variants(signatures)))
        if self.rounds < self.next_allowed:
            return None
        history = [record[0] for record in self.history]
        for period, repeats in ((1, 4), (2, 3), (3, 3)):
            if history[-period * repeats:] == history[-period:] * repeats:
                self.sent += 1
                self.next_allowed = self.rounds + 8
                self.history.clear()
                return period
        recent = list(self.history)
        if len(recent)>=6:
            families = {r[2] for r in recent[-6:]}
            same_seed_probe = None not in families and len(families)==1 and len(set(history[-6:]))>=4
            repeated_comments = False
            if len(recent)==9 and all(r[1] is not None for r in recent):
                patterns = [r[1] for r in recent]
                # Require at least five previously seen code+result combinations.
                repeated_comments = (len(set(patterns))<=4 and len(set(history))>len(set(patterns))
                                     and patterns[-1] in patterns[:-1])
            if same_seed_probe or repeated_comments:
                self.sent += 1
                self.next_allowed = self.rounds + 8
                self.history.clear()
                return "seed_sweep" if same_seed_probe else "comment_variants"
        return None


PROBE_CALL = re.compile(r"\b(?:node|php|python(?:3(?:\.\d+)?)?|ruby|perl)\s+-(?:e|c|r)\b")
BUDGET_MARKS = (80,140,200,228,242,247)


def fingerprint(value):
    return sha256(json.dumps(value,ensure_ascii=True,separators=(",",":")).encode()).digest()


class StallGuard:
    """Use only complete, in-session action/observation pairs. Never execute for the solver."""
    def __init__(self):
        self.recent=deque(maxlen=24)
        self.next_allowed=0
        self.recoveries=0

    def observe(self,actions,observations,start,n):
        if not actions or len(actions)!=len(observations):
            self.recent.clear()
            return None
        cmds=[]; results=[]
        for act,obs in zip(actions,observations):
            extra=obs.get("extra") or {}
            cmd=act.get("command")
            output=extra.get("raw_output")
            if (obs.get("role")!="tool" or not act.get("tool_call_id")
                    or act.get("tool_call_id")!=obs.get("tool_call_id")
                    or not isinstance(cmd,str) or not isinstance(output,str)
                    or type(extra.get("returncode")) is not int or extra.get("exception_info")):
                self.recent.clear()
                return None
            cmds.append(cmd)
            results.append((extra["returncode"],output))
        key=fingerprint((cmds,results))
        probe=(len(cmds)==1 and results[0][0]==0 and bool(results[0][1].strip()) and
               len(cmds[0])>=75 and PROBE_CALL.search(cmds[0]) and not EDIT.search(cmds[0]))
        shape=(cmds[0][:40],len(cmds[0]),len(results[0][1])) if probe else None
        self.recent.append((key,fingerprint(results),tuple(c[:30] for c in cmds),shape,start,start+1+len(actions)))
        if n<self.next_allowed:
            # A new result is preserved. During cooldown remove only
            # older copies of this exact round, without executing or vetoing it.
            repeats=[(r[4],r[5]) for r in list(self.recent)[:-1] if r[0]==key]
            if repeats and self.next_allowed-n in {7,4,1} and len(repeats)>=3:
                return dict(kind="persistent_cycle",window=len(self.recent),distinct=len({r[0] for r in self.recent}),notice=self.recoveries),repeats
            return None
        for size in (16,24):
            if len(self.recent)<size:continue
            rows=list(self.recent)[-size:]
            keys,outputs,prefixes,shapes,_,_=zip(*rows)
            if len(set(keys))<=size//3 and keys[-1] in keys[:-1]:
                kind="repeated_rounds"
            elif len(set(outputs))<=3 and len(set(prefixes))<=3 and outputs[-1] in outputs[:-1]:
                kind="unchanged_observations"
            elif None not in shapes and len(set(shapes))==1:
                kind="probe_series"
            else:continue
            # Retain the latest example of EACH distinct full command+result,
            # even if the similarity heuristic triggered on a much weaker match.
            seen=set(); redundant=[]
            for k,_,_,_,a,b in reversed(rows):
                if k in seen:redundant.append((a,b))
                seen.add(k)
            self.recoveries+=1
            self.next_allowed=n+10
            return dict(kind=kind,window=size,distinct=len(seen),notice=self.recoveries),redundant
        return None


def steering(signal,n,limit):
    if signal and (not limit or limit-n>8):
        if signal["kind"]=="persistent_cycle":
            text=("The same action has returned the same result again. Stop that sequence. "
                  "Use one different command that advances the patch. If it is already fixed, "
                  "move directly through the separate patch preparation, verification and submission steps.")
        elif signal["kind"]=="probe_series":
            text=("You have run a series of very similar probes. Preserve any different findings. "
                  "Combine the remaining cases in one small assertion-based check, then act on its result.")
        elif signal["notice"]==1:
            text=("You are stuck in a repeated sequence. Break it now. "
                  "On this turn use a different command. Check the actual worktree with "
                  "git status --short && git diff --stat unless already checked. "
                  "Next, make one minimal source edit if the required behavior is missing, "
                  "or verify the existing change against the issue and prepare the source-only patch.")
        elif signal["notice"]%2==0:
            text=("Repeated checks have not settled this issue. Return to the original acceptance criteria. "
                  "Use a different check that can change the decision. If a patch meets the criteria, "
                  "review the source-only patch and follow the submission instructions now.")
        else:
            text=("Reset the approach. Stop repeating the previous command sequence. Identify one concrete "
                  "remaining defect in the current checkout, then address it or verify and submit the current fix.")
    elif limit-n<=8:
        text=("Reserve separate commands for writing the source-only patch.txt, inspecting it, and the exact "
              "submission command in the original instructions. If the change is ready, do that now. "
              "Do not invent a result or submit an empty diff.")
    elif limit-n<=30:
        text=("Finish the smallest defensible fix. Run one targeted check, inspect the source diff and "
              "reserve at least three separate commands to create, inspect and submit patch.txt. "
              "Avoid unrelated exploration.")
    else:
        text=("Reconcile the requested behavior with the current checkout. If no change is present, "
              "move from broad exploration to one reproduction and a targeted edit. If the fix is ready, "
              "verify the relevant case and follow the original submission steps.")
    budget=f" {max(0,limit-n)} model calls remain." if limit>0 else ""
    return text+budget


class GuardedAgent(DefaultAgent):
    """Keep official costs, steps, checkout, actions and submission flow unchanged."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.reset_guards()

    def reset_guards(self):
        self.loop_guard=LoopGuard()
        self.context_guard=ContextGuard()
        self.stall_guard=StallGuard()
        self.review_sent=False
        self.last_guidance=-100

    def run(self,task="",**kwargs):
        self.reset_guards()
        return super().run(task,**kwargs)

    def query(self):
        history=self.messages
        # DefaultAgent increments n_calls before the request. A rejected request
        # still consumes one call. Never retry an action or a submitted patch.
        for emergency in (False,True):
            view=self.context_guard.view(history,emergency=emergency)
            self.messages=view
            try:
                response=super().query()
            except FormatError:
                self.loop_guard.history.clear()
                self.stall_guard.recent.clear()
                raise
            except Exception as exc:
                if emergency or type(exc).__name__!="ContextWindowExceededError":
                    raise
                if self.config.step_limit and self.n_calls>=self.config.step_limit:
                    raise
                continue
            finally:
                self.messages=history
            if view is not history or emergency:
                response.setdefault("extra",{})["context_guard"]=self.context_guard.receipt(history,emergency)
            if view is not history:
                history.append(response)
            return response
        raise AssertionError("unreachable")

    def guide(self,message,observations,start):
        """Advisory-only policy shared with deterministic offline replay."""
        if not observations or not isinstance(observations[-1].get("content"),str):
            self.loop_guard.history.clear()
            self.stall_guard.recent.clear()
            return
        actions=message.get("extra",{}).get("actions",[])
        last=observations[-1]
        period=self.loop_guard.observe(actions,observations)
        recovery=self.stall_guard.observe(actions,observations,start,self.n_calls)
        limit=self.config.step_limit
        n=self.n_calls
        due=(limit==250 and n in BUDGET_MARKS and (n-self.last_guidance>=6 or limit-n<=8))
        if recovery or due:
            signal,dropped=recovery if recovery else (None,[])
            count=self.context_guard.collapse(dropped)
            guidance=steering(signal,n,limit)
            last["extra"]["progress_guard"]=dict(signal or {"kind":"budget"},step=n,collapsed=count,
                                                remaining=max(0,limit-n),spans=dropped,guidance=guidance)
            self.last_guidance=n
        elif period:
            hint=VARIANT_NOTE if isinstance(period,str) else REMINDERS[self.loop_guard.sent-1]
            last["content"]+="\n\n[Agent reminder] "+hint
            last["extra"]["loop_guard"]={"period":period,"notice":self.loop_guard.sent}
        elif (not self.review_sent and not self.context_guard.events
              and (not limit or limit-n>=8)
              and any(shows_local_diff(a,o) for a,o in zip(actions,observations))):
            self.review_sent=True
            last["content"]+="\n\n[Patch review] "+REVIEW
            last["extra"]["patch_review"]=True

    def execute_actions(self,message):
        start=len(self.messages)-1
        observations=super().execute_actions(message)
        container_id=getattr(self.env,"container_id",None)
        if container_id and any(missing_container_id(obs)==container_id for obs in observations):
            raise InterruptAgentFlow({
                "role":"exit","content":"Infrastructure failure: the active Docker container no longer exists.",
                "extra":{"exit_status":"ContainerUnavailable","submission":"","infrastructure_error":True},
            })
        self.guide(message,observations,start)
        return observations
