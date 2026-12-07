"""OpenAI-style chat calls with a disk cache, a spending stop and retries.

Works with OpenRouter now and with a local vLLM server later (same API shape).
"""
import collections, hashlib, json, os, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
EXTRA = {"qwen/qwen3-14b": {"reasoning": {"enabled": False}},     # hybrid models: no hidden thinking
         "qwen/qwen3-32b": {"reasoning": {"enabled": False}}}


def openrouter_key():
    for line in open(f"{HERE}/../halo/.env"):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")


class Chat:
    def __init__(self, cache_file, budget, url=OPENROUTER, key=None, extra=None):
        """cache_file=None: no cache (for local models that get retrained under the same name).
        extra: added to every request body, e.g. {"chat_template_kwargs": {"enable_thinking": False}} for vLLM."""
        self.url, self.key, self.budget, self.cache_file, self.extra = url, key, budget, cache_file, extra or {}
        self.cache = json.load(open(cache_file)) if cache_file and os.path.exists(cache_file) else {}
        self.lock, self.spent, self.calls = threading.Lock(), collections.Counter(), 0

    def __call__(self, model, prompt, max_tokens):
        h = hashlib.sha1(f"{model}\n{max_tokens}\n{prompt}".encode()).hexdigest()
        if self.url != OPENROUTER:
            h = hashlib.sha1(f"{self.url}\n{h}".encode()).hexdigest()
        if h in self.cache:
            return self.cache[h]
        if os.environ.get("CACHE_ONLY") == "1":
            raise SystemExit("CACHE_ONLY=1 and this call is not cached: stopping instead of spending")
        if sum(self.spent.values()) > self.budget:
            raise SystemExit(f"spending stop: ${self.budget} reached")
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": 0, "usage": {"include": True}, **EXTRA.get(model, {}), **self.extra}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
                d = json.load(urllib.request.urlopen(req, timeout=120))
                out = (d["choices"][0]["message"]["content"] or "").strip()
                with self.lock:
                    self.spent[model] += (d.get("usage") or {}).get("cost", 0) or 0
                    if self.cache_file:
                        self.cache[h] = out
                    self.calls += 1
                return out
            except urllib.error.HTTPError as e:
                if e.code == 402:
                    raise SystemExit("402 from the API: no credits left")
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, KeyError):
                pass
            time.sleep(2 ** attempt)
        return ""

    def save(self):
        if not self.cache_file:
            return
        with self.lock:
            tmp = self.cache_file + ".tmp"
            json.dump(self.cache, open(tmp, "w"))
            os.replace(tmp, self.cache_file)

    def total(self):
        return sum(self.spent.values())
