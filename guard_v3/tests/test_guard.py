"""Offline checks for the opt-in guard. No shell actions are dispatched."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minisweagent.agents import get_agent
from minisweagent.exceptions import FormatError, Submitted, LimitsExceeded

from guarded_agent import (
    ELISION, TARGET_TOKENS, PRESSURE_TOKENS, REMINDERS,
    BUDGET_MARKS, ContextGuard, GuardedAgent, LoopGuard, StallGuard,
)


def observe(guard, command="A", output="raw", code=0, exception=None):
    call_id = f"call-{guard.rounds}"
    return guard.observe(
        [{"command": command, "tool_call_id": call_id}],
        [{"role": "tool", "tool_call_id": call_id, "content": "visible",
          "extra": {"raw_output": output, "returncode": code, "exception_info": exception}}],
    )


class FakeModel:
    def __init__(self, format_error_at=None):
        self.calls = 0
        self.format_error_at = format_error_at
        self.prompt_counts = []

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {}

    def format_message(self, **kwargs):
        return kwargs

    def query(self, messages):
        self.calls += 1
        self.prompt_counts.append(sum("[Agent reminder]" in m["content"] for m in messages))
        if self.calls == self.format_error_at:
            raise FormatError({"role": "user", "content": "format", "extra": {"interrupt_type": "FormatError"}})
        actions = [{"command": "dummy", "tool_call_id": str(self.calls)}]
        return {"role": "assistant", "content": "", "extra": {"actions": actions, "cost": .25}}

    def format_observation_messages(self, message, outputs, template_vars):
        return [{"role": "tool", "tool_call_id": message["extra"]["actions"][0]["tool_call_id"],
                 "content": "unmodified-response", "extra": outputs[0]}]


class FakeEnv:
    def __init__(self, submit_at=None):
        self.calls = []
        self.submit_at = submit_at

    def execute(self, action):
        self.calls.append(action["tool_call_id"])
        if len(self.calls) == self.submit_at:
            raise Submitted({"role": "exit", "content": "Submitted",
                             "extra": {"exit_status": "Submitted", "submission": "fixture-patch"}})
        return {"raw_output": "never-echo-this", "returncode": 0}

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {}


def build_agent(model, env, *, steps=25, cost=0):
    config = {"agent_class": "guarded_agent.GuardedAgent", "step_limit": steps, "cost_limit": cost,
              "system_template": "test", "instance_template": "{{task}}"}
    return get_agent(model, env, config)


class TestGuard(unittest.TestCase):
    def test_one_patch_check_does_not_delay_submission(self):
        class DiffEnv(FakeEnv):
            def execute(self, action):
                output = super().execute(action)
                output["raw_output"] = "diff --git a/a b/a\n@@ -1 +1 @@\n-a\n+b"
                return output

        class DiffModel(FakeModel):
            def query(self, messages):
                msg = super().query(messages)
                msg["extra"]["actions"][0]["command"] = "git diff -- a"
                return msg

        for steps, expected in [(25,1),(5,0)]:
            agent = build_agent(DiffModel(), DiffEnv(submit_at=3), steps=steps)
            self.assertEqual(agent.run()["submission"], "fixture-patch")
            self.assertEqual(agent.n_calls, 3)
            obs = [x for x in agent.messages if x["role"] == "tool"]
            self.assertEqual(sum("[Patch review]" in x["content"] for x in obs), expected)
            self.assertTrue(all("[Patch review]" not in x["extra"]["raw_output"] for x in obs))

    def test_patch_review_requires_complete_diff_and_matched_action(self):
        from guarded_agent import shows_local_diff
        sample = {"command":"cat patch.txt","tool_call_id":"1"}
        out = {"raw_output":"diff --git a/a b/a\n@@ -1 +1 @@\n-abc\n+xyz","returncode":0}
        obs = {"extra":out,"tool_call_id":"1"}
        self.assertTrue(shows_local_diff(sample,obs))
        self.assertFalse(shows_local_diff(sample,obs | {"tool_call_id":"2"}))
        self.assertFalse(shows_local_diff(sample,obs | {"extra":out | {"raw_output":"empty"}}))
        self.assertFalse(shows_local_diff(sample | {"command":"git show"},obs))
        self.assertFalse(shows_local_diff(sample,obs | {"extra":out | {"returncode":1}}))

    def test_periods_and_cooldown(self):
        for seq, first, second in [("A", 4, 12), ("AB", 6, 14), ("ABC", 9, 18)]:
            guard = LoopGuard()
            hits = [(i, period) for i, cmd in enumerate(seq * 25, 1)
                    if (period := observe(guard, cmd))]
            self.assertEqual(hits, [(first, len(seq)), (second, len(seq))])

    def test_different_outputs_and_errors_are_progress(self):
        guard = LoopGuard()
        for i in range(10):
            self.assertIsNone(observe(guard, output=f"progress {i}"))
            self.assertIsNone(observe(guard, code=i))
            self.assertIsNone(observe(guard, exception=f"error {i}"))

    def test_multi_action_requires_all_results(self):
        guard = LoopGuard()
        actions = [{"command": "a"}, {"command": "b"}]
        obs = [{"role": "user", "extra": {"raw_output": "yes", "returncode": 0}},
               {"role": "user", "extra": {"raw_output": "no", "returncode": 1}}]
        for i in range(10):
            obs[0]["extra"]["raw_output"] = str(i)
            self.assertIsNone(guard.observe(actions, obs))
        self.assertIsNone(guard.observe(actions, obs[:1]))
        self.assertEqual([guard.observe(actions, obs) for _ in range(4)], [None, None, None, 1])

    def test_step_limit_and_visible_reminders(self):
        model, env = FakeModel(), FakeEnv()
        agent = build_agent(model, env)
        self.assertIsInstance(agent, GuardedAgent)
        result = agent.run("fixture")
        self.assertEqual(result, {"exit_status": "LimitsExceeded", "submission": ""})
        self.assertEqual(agent.n_calls, 25)
        self.assertEqual(env.calls, [str(i) for i in range(1, 26)])
        self.assertEqual(model.prompt_counts[:16], [0] * 4 + [1] * 8 + [2] * 4)
        # Confirmation at round 16 coalesces the duplicate results in the
        # projection, leaving both original reminders in the full record.
        self.assertEqual(model.prompt_counts[16:], [0] * 9)
        self.assertEqual(agent.messages[33]["extra"]["progress_guard"]["collapsed"],15)
        observations = [m for m in agent.messages if m["role"] == "tool"]
        self.assertTrue(all(m["extra"]["raw_output"] == "never-echo-this" for m in observations))
        self.assertTrue(all("never-echo-this" not in m["content"] for m in observations))
        self.assertIn(REMINDERS[0], observations[3]["content"])
        self.assertEqual(observations[3]["extra"]["loop_guard"], {"period": 1, "notice": 1})

    def test_cost_limit(self):
        model, env = FakeModel(), FakeEnv()
        agent = build_agent(model, env, cost=1.25)
        self.assertEqual(agent.run()["exit_status"], "LimitsExceeded")
        self.assertEqual((agent.n_calls, len(env.calls), agent.cost), (5, 5, 1.25))

    def test_real_submission_propagates(self):
        agent = build_agent(FakeModel(), FakeEnv(submit_at=6))
        self.assertEqual(agent.run(), {"exit_status": "Submitted", "submission": "fixture-patch"})

    def test_format_error_breaks_repetition(self):
        model, env = FakeModel(format_error_at=4), FakeEnv()
        agent = build_agent(model, env, steps=9)
        self.assertEqual(agent.run()["exit_status"], "LimitsExceeded")
        self.assertEqual(model.prompt_counts, [0] * 8 + [1])
        self.assertEqual(len(env.calls), 8)


def history_fixture(count=14, tokens=60_000):
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "issue"}]
    for i in range(count):
        usage = {"prompt_tokens": tokens}
        messages.append({"role": "assistant", "content": f"turn-{i}", "tool_calls": [{"id": str(i)}],
                         "extra": {"response": {"usage": usage}}})
        raw = "head" + str(i) + "x" * 3800 + "tail"
        messages.append({"role": "tool", "content": raw, "tool_call_id": str(i),
                         "extra": {"raw_output": raw, "returncode": 0}})
    return messages


class TestContextAndContainer(unittest.TestCase):
    def test_persistent_projection_preserves_order_and_originals(self):
        context = ContextGuard()
        history = history_fixture()
        original = deepcopy(history)
        view = context.view(history)
        self.assertIsNot(view, history)
        self.assertEqual(view[:2], history[:2])
        self.assertLess(len(view),len(history))
        self.assertEqual(view[-16:-1],history[-16:-1])
        self.assertEqual(view[-1]["tool_call_id"],history[-1]["tool_call_id"])
        self.assertTrue(view[-1]["content"].startswith(history[-1]["content"]))
        self.assertEqual([m["tool_call_id"] for m in view if m["role"]=="tool"],
                         [m["tool_calls"][0]["id"] for m in view if m["role"]=="assistant"])
        view[3]["extra"]["raw_output"]="simulated model-side mutation"
        self.assertEqual(history,original)
        hidden=set(context.hidden)
        history.extend(history_fixture(1,25_000)[2:])
        context.view(history)
        self.assertTrue(hidden<=context.hidden)
        self.assertEqual(len(context.events),1)

    def test_absent_usage_small_tools_and_short_history(self):
        for tokens in [None,"60000",35_000]:
            history=history_fixture(tokens=tokens)
            self.assertIs(ContextGuard().view(history),history)
        history=history_fixture(count=90,tokens=None)
        for m in history:
            if m["role"]=="tool":m["content"]="ok"
            if m["role"]=="assistant":m["tool_calls"][0]["function"]={"arguments":"x"*2500}
        context=ContextGuard()
        self.assertLess(len(context.view(history)),len(history))
        self.assertLessEqual(context.estimated,TARGET_TOKENS)

    def test_projection_continues_past_forty_eight_old_tools(self):
        history=history_fixture(70,20000)
        context=ContextGuard()
        for k in range(140):
            context.view(history)
            self.assertLess(context.estimated,PRESSURE_TOKENS)
            history.extend(history_fixture(1,20000)[2:])
        self.assertGreater(len(context.hidden),96)
        self.assertGreater(len(context.events),4)

    def test_real_query_cost_and_saved_history(self):
        class CaptureModel(FakeModel):
            def query(self, messages):
                self.view = messages
                return super().query(messages)

        model = CaptureModel()
        agent = build_agent(model, FakeEnv(), steps=1)
        agent.messages = history_fixture()
        original = deepcopy(agent.messages)
        response = agent.query()
        self.assertLess(len(model.view),len(original)+1)
        self.assertEqual(agent.serialize()["messages"][:-1], original)
        self.assertIs(agent.messages[-1], response)
        self.assertEqual((agent.n_calls, agent.cost), (1, 0.25))
        self.assertGreater(response["extra"]["context_guard"]["omitted_messages"], 0)
        with self.assertRaises(LimitsExceeded):
            agent.query()
        self.assertEqual(agent.messages[:-1], original)

    def test_query_failure_restores_full_history(self):
        agent = build_agent(FakeModel(format_error_at=1), FakeEnv())
        agent.messages = history_fixture()
        original = deepcopy(agent.messages)
        with self.assertRaises(FormatError):
            agent.query()
        self.assertEqual(agent.messages, original)
        self.assertEqual(agent.n_calls, 1)

    def test_missing_container_requires_exact_remote_identity(self):
        identifier = "a" * 64
        signature = f"Error response from daemon: No such container: {identifier}"

        class Env(FakeEnv):
            container_id = identifier

            def execute(self, action):
                self.calls.append(action["tool_call_id"])
                return {"raw_output": raw, "returncode": code, "exception_info": ""}

        for raw, code, should_exit in [
            (signature + "\n", 1, True), (signature, 0, False), (signature, -1, False),
            (signature[:-1] + "b", 1, False), (signature[:-1], 1, False),
            ("log: " + signature, 1, False), (signature + "\nother", 1, False),
            (signature, None, False), (None, 1, False),
        ]:
            env = Env()
            agent = build_agent(FakeModel(), env, steps=2)
            result = agent.run()
            expected = "ContainerUnavailable" if should_exit else "LimitsExceeded"
            self.assertEqual(result["exit_status"], expected)
            self.assertEqual(result["submission"], "")
            self.assertEqual(len(env.calls), 1 if should_exit else 2)
            if should_exit:
                self.assertTrue(result["infrastructure_error"])
                self.assertEqual(agent.messages[-2]["extra"]["raw_output"], raw)


def cmd(i,seed=1,variant="x"):
    return f"""cd /repo && python -c "
import numpy as np
np.random.seed({seed})
# sample {i}
print(check_object_for_regressions('{variant}'))
" """


class VariantTests(unittest.TestCase):
    def test_seed_sweep(self):
        guard=LoopGuard()
        events=[observe(guard,cmd(i,i),f"result {i}.1000") for i in range(6)]
        self.assertEqual(events,[None]*5+["seed_sweep"])

    def test_comment_cycle(self):
        guard=LoopGuard()
        events=[observe(guard,cmd(i,variant=str(i%3)),f"value {i%3}") for i in range(9)]
        self.assertEqual(events,[None]*8+["comment_variants"])

    def test_changing_program_does_not_trigger(self):
        guard=LoopGuard()
        for i in range(15):
            self.assertIsNone(observe(guard,cmd(i,i,str(i)),f"row {i}"))

    def test_no_masking_without_seed_or_on_error(self):
        for code in (0,1):
            guard=LoopGuard()
            for i in range(12):
                c=cmd(i,i)
                if not code:
                    c=c.replace("np.random.seed","select_index")
                self.assertIsNone(observe(guard,c,f"score {i}",code))

    def test_reset_matters(self):
        guard=LoopGuard()
        for i in range(10):
            if i==5:guard.history.clear()
            self.assertIsNone(observe(guard,cmd(i,i),f"score {i}"))


def validate(history, view):
    """A projected message stream must retain its prefix and complete tool exchanges."""
    if history[:2] != view[:2]:
        raise AssertionError("The system or task changed")
    expected = []
    for message in view[2:]:
        if message["role"] == "tool":
            if not expected or message["tool_call_id"] != expected.pop(0):
                raise AssertionError("Unmatched tool result")
        else:
            if expected or message["role"] not in {"assistant", "user"}:
                raise AssertionError("Missing tool results or unexpected role")
            expected = [call["id"] for call in message.get("tool_calls") or []]
    if expected:
        raise AssertionError("Incomplete final tool exchange")


class ContextWindowExceededError(Exception):
    pass


class QueryFailure(FakeModel):
    def __init__(self, errors):
        super().__init__()
        self.errors=list(errors)
        self.views=[]

    def query(self,messages):
        self.views.append(len(messages))
        if self.errors:
            raise self.errors.pop(0)
        return super().query(messages)


class RecoveryTests(unittest.TestCase):
    def test_projection_is_monotone_and_keeps_prefix_and_latest_evidence(self):
        ms=history_fixture(85,tokens=39_000)
        ms[1]['content']='<relevant_experiences>memory</relevant_experiences>\nissue'
        for k,c in [(2,'git diff'),(4,"sed -i 's/foo/bar/' a.py"),(6,'python -m pytest -q')]:
            ms[k]['extra']['actions']=[{'command':c}]
        original=deepcopy(ms)
        g=ContextGuard()
        v=g.view(ms)
        validate(ms,v)
        for i in [2,3,4,5,6,7]:
            self.assertIn(ms[i],v)
        self.assertEqual(v[-2],ms[-2])
        self.assertEqual(g.events[-1]['kept_anchors'],{'edit':4,'diff':2,'check':6})
        self.assertLessEqual(g.estimated,TARGET_TOKENS)
        self.assertEqual(ms,original)
        self.assertEqual(g.view(ms),v)

    def test_burst_and_multi_actions(self):
        ms=history_fixture(1,tokens=1100)
        for i in range(1,22):
            ms[2]['tool_calls'].append({'id':str(i)})
            ms.append({'role':'tool','tool_call_id':str(i),'content':'A'*12000+'end',
                       'extra':{'raw_output':'PRIVATE_RAW','returncode':0}})
        g=ContextGuard()
        history=deepcopy(ms)
        v=g.view(ms)
        validate(ms,v)
        self.assertTrue(g.clips)
        self.assertLess(g.estimated,PRESSURE_TOKENS)
        self.assertEqual(history,ms)
        self.assertTrue(all('PRIVATE_RAW' not in (m['content'] or '') for m in v))

    def test_usage_plus_recent_burst_checks_before_query(self):
        history=history_fixture(20,46_000)
        history[-1]['content']='x'*12500
        g=ContextGuard()
        v=g.view(history)
        validate(history,v)
        self.assertEqual(g.events[0]['reason'],'usage')
        self.assertLess(len(v),len(history))

    def test_format_failures_do_not_orphan_tools(self):
        ms=history_fixture(80,tokens=60000)
        ms.insert(92,{'role':'user','content':'format','extra':{'interrupt_type':'FormatError'}})
        ms.append({'role':'user','content':'format','extra':{'interrupt_type':'FormatError'}})
        view=ContextGuard().view(ms)
        validate(ms,view)
        self.assertTrue(view[-1]['content'].startswith('format'))

    def test_retry_spends_a_call_and_sends_no_duplicate_action(self):
        model=QueryFailure([ContextWindowExceededError()])
        env=FakeEnv()
        agent=build_agent(model,env,steps=2)
        agent.messages=history_fixture(21,tokens=10000)
        original=deepcopy(agent.messages)
        agent.step()
        self.assertEqual(agent.n_calls,2)
        self.assertEqual(agent.cost,.25)
        self.assertEqual(len(env.calls),1)
        self.assertLess(model.views[-1],model.views[0])
        self.assertEqual(original,agent.messages[:-2])
        self.assertTrue(agent.messages[-2]['extra']['context_guard']['recovery'])
        with self.assertRaises(LimitsExceeded):agent.query()

    def test_only_retry_once_and_only_for_context(self):
        for errors,steps,n,typ in [
                ([ContextWindowExceededError()]*2,5,2,ContextWindowExceededError),
                ([ContextWindowExceededError()],1,1,ContextWindowExceededError),
                ([ConnectionError()],5,1,ConnectionError),
                ([FormatError({'role':'user','content':'x'})],5,1,FormatError)]:
            agent=build_agent(QueryFailure(errors),FakeEnv(),steps=steps)
            agent.messages=history_fixture(25,20000)
            before=deepcopy(agent.messages)
            with self.assertRaises(typ):agent.step()
            self.assertEqual(agent.messages,before)
            self.assertEqual(agent.n_calls,n)
            self.assertFalse(agent.env.calls)

    def test_budget_sends_recovery_without_false_submission(self):
        class Unique(FakeEnv):
            def execute(self,action):
                d=super().execute(action)
                d['raw_output']='result '+str(len(self.calls))
                return d
        agent=build_agent(FakeModel(),Unique(),steps=250)
        out=agent.run('issue')
        self.assertEqual(out,{'exit_status':'LimitsExceeded','submission':''})
        self.assertEqual(agent.n_calls,250)
        self.assertEqual(len(agent.env.calls),250)
        checkpoints=[m['extra']['progress_guard'] for m in agent.messages if 'progress_guard' in m.get('extra',{})]
        self.assertEqual([c['step'] for c in checkpoints],list(BUDGET_MARKS))
        self.assertEqual(checkpoints[-1]['remaining'],3)

    def test_distinct_results_preserved_and_partial_round_resets(self):
        def put(g,i,cmd='grep abc',output='match',code=0,skip=False):
            action={'command':cmd,'tool_call_id':str(i)}
            obs={'role':'tool','tool_call_id':str(i),'extra':{'raw_output':output,'returncode':code}}
            return g.observe([action],[] if skip else [obs],i*2,i+1)
        g=StallGuard()
        for i in range(25):
            self.assertIsNone(put(g,i,skip=(i==12)))
        g=StallGuard()
        for i in range(50):self.assertIsNone(put(g,i,output='progress'+str(i)))
        g=StallGuard()
        for i in range(16):
            cmd='cd /project && python -c "print('+str(100+i)+')"'
            r=put(g,i,cmd=cmd)
        signal,dupes=r
        self.assertEqual(signal['kind'],'unchanged_observations')
        self.assertFalse(dupes)

    def test_recovery_is_ephemeral_preserves_original_evidence(self):
        class Observe(FakeModel):
            def __init__(self):
                super().__init__()
                self.views=[]
            def query(self,ms):
                self.views.append(deepcopy(ms))
                return super().query(ms)
        model=Observe()
        env=FakeEnv(submit_at=18)
        agent=build_agent(model,env,steps=250)
        self.assertEqual(agent.run('fixture')['submission'],'fixture-patch')
        self.assertEqual(len(env.calls),18)
        self.assertEqual(len(model.views[16]),5)
        self.assertTrue(model.views[16][-1]['content'].startswith('[Automated harness checkpoint]'))
        self.assertEqual(model.views[16][-1]['role'],'user')
        self.assertEqual(model.views[17][-1]['role'],'tool')
        self.assertEqual(len([m for m in agent.messages if m['role']=='user']),1)
        self.assertEqual(len([m for m in agent.messages if m['role']=='assistant']),18)
        self.assertTrue(all(m['extra']['raw_output']=='never-echo-this'
                            for m in agent.messages if m['role']=='tool'))

class TestLauncher(unittest.TestCase):
    def config(self, guarded, memory=None):
        from run_agent_guard import configure

        base = {
            "agent": {"instance_template": "<pr_description>{{task}}</pr_description>\n/testbed\n## Recommended Workflow"},
            "environment": {"timeout": 60},
            "model": {"model_kwargs": {"parallel_tool_calls": True}},
        }
        return configure(
            base, "owner/project", guarded=guarded, seed=0, memory=memory,
            block_template="<relevant_experiences>\n{experience}\n</relevant_experiences>\n\n",
        )

    def test_matched_policy_settings(self):
        from run_agent_guard import WORKFLOW

        standard = self.config(False)
        guarded = self.config(True)
        self.assertEqual(standard["agent"]["agent_class"], "default")
        self.assertEqual(guarded["agent"]["agent_class"], "guarded_agent.GuardedAgent")
        self.assertEqual(standard["environment"], guarded["environment"])
        self.assertEqual(standard["environment"]["cwd"], "/project")
        self.assertEqual(standard["environment"]["container_timeout"], "24h")
        self.assertEqual(standard["environment"]["run_args"], ["--rm", "--network=none", "--pull=never"])
        self.assertEqual(standard["model"], guarded["model"])
        self.assertEqual(standard["model"]["model_kwargs"], {
            "temperature": 0.5, "seed": 0, "parallel_tool_calls": True,
        })
        for config in (standard, guarded):
            self.assertEqual(config["agent"]["step_limit"], 250)
            self.assertEqual(config["agent"]["cost_limit"], 3.0)
        self.assertIn(WORKFLOW, guarded["agent"]["instance_template"])
        self.assertEqual(guarded["agent"]["instance_template"].replace(WORKFLOW, ""),
                         standard["agent"]["instance_template"])

    def test_memory_is_literal_and_does_not_change_workflow(self):
        from jinja2 import StrictUndefined, Template

        for guarded in (True, False):
            template = self.config(guarded, "Inspect {{variable}} in /testbed")["agent"]["instance_template"]
            rendered = Template(template, undefined=StrictUndefined).render(task="task")
            self.assertTrue(rendered.startswith(
                "<relevant_experiences>\nInspect {{variable}} in /testbed\n</relevant_experiences>\n\n"
            ))
            self.assertIn("<pr_description>task</pr_description>", rendered)
            for text in ("", " \n", "{% endraw %}", "{%- endraw -%}", "{{task}}", "</relevant_experiences>"):
                with self.assertRaises(ValueError):
                    self.config(guarded, text)


if __name__ == "__main__":
    unittest.main()

