"""Answer stand-alone questions with images through one local server per job; retain answers and reasoning."""
from __future__ import annotations

import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import protocol
from caption_vllm import client, serve, stop


def ask(client, question: str, images: list[str], reasoning_effort: str) -> dict:
    """{"answer"} or {"error"}, with "reasoning" when the model gave it."""
    import openai
    parts = [{"type": "text", "text": question},
             *({"type": "image_url", "image_url": {"url": Path(p).as_uri()}} for p in images)]
    # No max_tokens: the model reasons first, and a cap could cut the answer off.
    try:
        done = client.chat.completions.create(model="asker", reasoning_effort=reasoning_effort,
                                              messages=[{"role": "user", "content": parts}])
    except openai.OpenAIError as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    choice = done.choices[0]
    reasoning = getattr(choice.message, "reasoning", None) or getattr(choice.message, "reasoning_content", None)
    text = (choice.message.content or "").strip()
    if text:
        out = {"answer": text}
    elif choice.finish_reason == "length":
        out = {"error": "the model used up its output before answering: ask for less in one query"}
    else:
        out = {"error": "empty answer"}
    return {**out, "reasoning": reasoning} if reasoning else out


def main() -> int:
    job = protocol.load_job()
    messages = protocol.messages(job)
    proc, url, key, load_s = serve(job)
    messages.send("ready", info={"load_s": round(load_s, 2)})
    log = str(protocol.log_path(job, "vllm"))

    def one(c, item) -> None:
        index, started = item["index"], time.time()
        messages.send("item_started", index=index, log=log)
        try:
            got = ask(c, item["question"], item["images"], job["reasoning_effort"])
        except Exception as exc:          # noqa: BLE001 -- this query's error; the others go on
            messages.send("item", index=index, ok=False, error=f"{type(exc).__name__}: {exc}",
                          traceback=traceback.format_exc(), started=started, ended=time.time(), log=log)
            return
        fields = ({"ok": True, "outputs": {}, "info": got} if "answer" in got else
                  {"ok": False, "error": got["error"], "info": got})
        messages.send("item", index=index, **fields, started=started, ended=time.time(), log=log)

    try:
        with client(url, key, float(job["request_timeout_s"])) as c, \
                ThreadPoolExecutor(max_workers=max(1, min(int(job["concurrent_requests"]), len(job["items"])))) as pool:
            for f in [pool.submit(one, c, item) for item in job["items"]]:
                f.result()
    finally:
        stop(proc)
    messages.send("job_done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
