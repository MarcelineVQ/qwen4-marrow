"""Compares the prompts of a running server with those that the template in the model's file makes.
usage: template.py TEMPLATE.jinja MODEL.gguf [URL]    (needs jinja2)"""
import json, subprocess, sys, urllib.request, os
import jinja2, jinja2.ext, jinja2.sandbox
class Generation(jinja2.ext.Extension):
    tags = {"generation"}
    def parse(self, parser):
        line = next(parser.stream).lineno
        return jinja2.nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True)).set_lineno(line)
def no(why): raise ValueError(why)
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
env.globals["raise_exception"] = no
template = env.from_string(open(sys.argv[1]).read())
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8116"
tools = [{"type": "function", "function": {"name": "bash", "description": "Runs a \"command\"\n\tin a shell — é", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number", "default": 1.5}, "x": {"enum": [None, True, []]}}, "required": ["command"]}}}]
call = lambda a: {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": a}}
user = {"role": "user", "content": "What's here?  "}
long = [{"role": "system", "content": "Be brief."}, user, {"role": "assistant", "content": "\n\nLooking. ", "reasoning_content": " I look.\n", "tool_calls": [call({"command": "ls -l\ncat 'a'", "timeout": 5, "x": {"a": [1, "é"]}}), call({})]},
        {"role": "tool", "tool_call_id": "c1", "content": "a\nb\n"}, {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "two "}, {"type": "text", "text": "parts"}]},
        {"role": "assistant", "content": "Two files."}, {"role": "user", "content": "日本語 🙂 thanks"}]
cases = [([user], {}, None), ([user], {"enable_thinking": False}, None), ([user], {"reasoning_effort": "low"}, tools), (long, {}, tools), (long, {"enable_thinking": False}, tools),
         (long, {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": False}, None)]
bad = 0
for n, (messages, kwargs, use) in enumerate(cases):
    want = template.render(messages=messages, tools=use, add_generation_prompt=True, **kwargs)
    sent = json.loads(json.dumps(messages))
    for m in sent:
        for c in m.get("tool_calls", []): c["function"]["arguments"] = json.dumps(c["function"]["arguments"])
    body = {"messages": sent, "chat_template_kwargs": kwargs} | ({"tools": use} if use else {})
    got = json.load(urllib.request.urlopen(urllib.request.Request(url + "/apply-template", json.dumps(body).encode())))
    ids = subprocess.run([os.path.dirname(os.path.abspath(__file__)) + "/../build/qwen4-marrow", sys.argv[2], "--tokens"], input=want.encode(), capture_output=True, check=True).stdout.decode().strip()
    same = got["prompt"] == want, ",".join(map(str, got["tokens"])) == ids
    print(n, len(got["tokens"]), "tokens; text and tokens the same:", *same)
    if not all(same):
        bad += 1
        at = next((i for i, (a, b) in enumerate(zip(want, got["prompt"])) if a != b), 0)
        print("  want", repr(want[max(at - 40, 0):at + 60])); print("  got ", repr(got["prompt"][max(at - 40, 0):at + 60]))
sys.exit(bad > 0)
