import json, os, http.client, pathlib

base = pathlib.Path(
    os.environ.get("BADGER_HOME", pathlib.Path.home() / ".config/badger-inference")
)
profiles = json.loads((base / "models.json").read_text())
alias = "Jundot-Qwen3.8-Flash-Next-oQ4e-mtp"
if alias not in profiles:
    alias = "flash-next"
port = profiles[alias]["port"]
key = (base / (alias + ".key")).read_text().strip()
requests = [
    ("What is six times seven? Reply in digits only.", "42"),
    ("What is the capital of France? Reply with the city name only.", "Paris"),
    ("Return only the result of 123 + 456, as digits.", "579"),
    (
        "The passphrase is AMBER. "
        + ("This is neutral filler. " * 500)
        + "What is the passphrase? Reply with one word.",
        "AMBER",
    ),
    ("What is six times seven? Reply in digits only.", "42"),
]
failed = 0
for prompt, expected in requests:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(
            dict(
                model=alias,
                messages=[dict(role="user", content=prompt)],
                temperature=0,
                stream=False,
                max_tokens=32,
            )
        ),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    r = c.getresponse()
    obj = json.load(r)
    answer = (
        obj["choices"][0]["message"]["content"].strip() if r.status == 200 else str(obj)
    )
    print(len(prompt), expected, repr(answer), answer == expected, flush=True)
    c.close()
    failed += int(answer != expected)
if failed:
    raise SystemExit(f"{failed} unexpected responses")
