"""Model-independent stream tests plus optional checks against the tokenizer extracted by Setup."""
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest

from serve.frontend import ChatTemplate, OutputParser, effort_kwargs, openai_to_messages
from tools import maya_quants

TOOL = {"name": "lookup", "parameters": {"type": "object", "properties": {
    "zip": {"type": "string"}, "count": {"type": "integer"}, "json": {"type": "object"}}}}
CALL = (' to=lookup<|message|><atem:function_calls>\n<atem:invoke name="lookup">\n'
        '<atem:parameter name="zip">123</atem:parameter>\n<atem:parameter name="count">2</atem:parameter>\n'
        '<atem:parameter name="json">{"k":true}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
NEXT = "<|eom|><|start|>assistant"


def parse(*parts, single=False):
    p = OutputParser(tools=[TOOL], glimmer=True, single_tool=single)
    events = [ev for part in parts for ev in p.feed(part)] + p.finish()
    return ("".join(e.text for e in events if e.kind == "content"),
            "".join(e.text for e in events if e.kind == "reasoning"),
            [e.call for e in events if e.kind == "tool_call"])


class GlimmerProtocol(unittest.TestCase):
    def run_turn(self, scripts, blocked):
        from serve.server import ByteTokenizer, Service, StrataEngine

        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|eot|>", "<|end_of_text|>"]

        tok = Tok()
        turns = []
        states = []

        class Engine:
            max_context = 8192
            info = {"engine_kind": "glimmer"}
            sampling_keys = staticmethod(StrataEngine.sampling_keys)

            def generate(self, ids, max_new, sampling, cancel):
                keys = StrataEngine._request_sampling_keys(self, sampling)
                turns.append(keys.split(" turn=")[1].split()[0])
                states.append(svc.metrics()["live"]["state"])
                yield from tok.encode(scripts[len(turns) - 1], parse_special=True)

        svc = Service(Engine(), tok, SimpleNamespace(glimmer=True))
        events = [ev for kind, ev in svc.run([1], False, [TOOL], 2000, {"_blocked": blocked}, threading.Event())
                  if kind == "event"]
        self.assertEqual(states, ["reading"] * len(scripts))
        return turns, [ev.call.name for ev in events if ev.kind == "tool_call"], \
            [ev.text for ev in events if ev.kind == "content"]

    def test_last_tool_before_guard(self):
        start = " to=self<|message|>test" + NEXT
        for end in ("<|eot|>", "<|end_of_text|>"):
            for blocked in ({}, {"_keep": ([2], False, set())}):
                turns, calls, text = self.run_turn([start + CALL + end], blocked)
                self.assertEqual((len(turns), calls, text), (1, ["lookup"], []))
        turns, calls, text = self.run_turn([CALL + NEXT + CALL + "<|eot|>"], {})
        self.assertEqual((len(turns), calls, text), (1, ["lookup", "lookup"], []))

    def test_empty_and_blocked_turns_still_continue(self):
        from serve import loop_guard
        args = parse(CALL)[2][0].arguments
        key = ("lookup", loop_guard.args_key(args))
        for body, blocked in ((" to=user<|message|>", {"_keep": ([2], False, set())}),
                              (CALL, {key: (loop_guard.ToolRepeat("lookup", 4), [2], False)})):
            turns, calls, text = self.run_turn([body + "<|eot|>", " to=user<|message|>OK<|eot|>"], blocked)
            self.assertEqual((len(turns), calls, "".join(text)), (2, [], "OK"))
            self.assertEqual(turns[0], turns[1])

    def test_recipient_boundaries(self):
        text = (" to=self<|message|>private" + NEXT + " to=commentary<|message|>One. " +
                NEXT + " to=user<|message|>Two. <tool_call>example</tool_call><|eot|>")
        for i in range(len(text)+1):
            self.assertEqual(parse(text[:i], text[i:]), ("One. Two. <tool_call>example</tool_call>", "private", []))
        self.assertEqual(parse(*" to=self<|message|>unfinished<|eo"), ("", "unfinished", []))
        self.assertEqual(parse(*"<|message|>ok"), ("ok", "", []))

    def test_tools(self):
        body = CALL + NEXT + CALL
        calls = parse(*body)[2]
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0].id, calls[1].id)
        self.assertEqual(calls[0].arguments, {"zip": "123", "count": 2, "json": {"k": True}})
        self.assertEqual(len(parse(*body, single=True)[2]), 1)
        for malformed in (CALL[:-5], CALL.replace('name="lookup"', 'name="other"'), CALL.replace("lookup", "other")):
            self.assertEqual(parse(*malformed), ("", "", []))

    def test_defaults(self):
        cfg = {"exe": "/build/maya-glimmer"}
        self.assertEqual(maya_quants.family_of(cfg), "glimmer")
        self.assertEqual(maya_quants.model_defaults(cfg), ({"temperature": 1.0, "top_p": .95, "top_k": 64}, "xhigh"))
        self.assertEqual(maya_quants.default_thinking_budget(cfg), 0)

    @unittest.skipUnless(os.getenv("GLIMMER_TOKENIZER"), "set GLIMMER_TOKENIZER to the extracted directory")
    def test_gguf_template(self):
        from tools.strata_tokenizer import Tokenizer
        folder = Path(os.environ["GLIMMER_TOKENIZER"])
        template = ChatTemplate(folder / "chat_template.jinja")
        tok = Tokenizer.from_dir(folder)
        self.assertTrue(template.glimmer)
        for level, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            text = template.render([{"role": "user", "content": "😀 <|start|> 0123"}],
                                   current_date="2026-12-21", **effort_kwargs(level))
            self.assertIn(f"Reasoning strength: {strength}.", text)
            self.assertEqual(text.count("<|start|>assistant"), 1)
            self.assertEqual(text.count("<|start|>"), 3)
            ids = tok.encode(text, parse_special=True)
            self.assertEqual(ids.count(200000), 1)
            self.assertEqual(ids[0], 200000)
        call = parse(CALL)[2][0].to_openai()
        msgs, tools, kw = openai_to_messages({"messages": [
            {"role": "user", "content": "Lookup"},
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "content": "ok", "tool_call_id": call["id"]}],
            "tools": [{"type": "function", "function": TOOL}]}, glimmer=True)
        text = template.render(msgs, tools=tools, **kw)
        self.assertIn('<|start|>tool lookup<|message|>', text)
        self.assertIn('<atem:parameter name="zip">123</atem:parameter>', text)
