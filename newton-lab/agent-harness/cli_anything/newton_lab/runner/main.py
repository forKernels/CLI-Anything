"""The entry point Blender's Python executes. One request in, one result out.

    <blender>/python/bin/python.exe runner/main.py --request req.json --out res.json

Never imported by the CLI front end, which runs under an ordinary Python that
has click but no newton. The two halves talk in JSON files, not on stdout,
because stdout is not ours: warp's device printf writes there from inside a
kernel - "nefc overflow - please increase njmax to N" arrives that way - and
that channel has to stay readable as engine output.

Its own directory goes on sys.path so `import boot` resolves. Nothing here
imports cli_anything, so the front end's package name cannot shadow the real
`newton` module.
"""

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import boot  # noqa: E402

HANDLERS = {
    "info": "run_info",
    "signature": "run_signature",
    "scene": "run_scene",
    "probe": "run_probe",
}


def main():
    ap = argparse.ArgumentParser(description="newton-lab-cli engine runner")
    ap.add_argument("--request", required=True, help="request JSON file")
    ap.add_argument("--out", required=True, help="result JSON file")
    args = ap.parse_args()

    with open(args.request, "r", encoding="utf-8") as fh:
        request = json.load(fh)

    result = {"ok": False, "command": request.get("command")}
    try:
        sim = boot.load_sim(request["newton_lab"])
        wp, newton, log = boot.engine(
            sim, request.get("deps") or "", request.get("device"))

        module_name = HANDLERS.get(request["command"])
        if module_name is None:
            raise RuntimeError(f"unknown command {request['command']!r}")

        handler = __import__(module_name)
        payload = handler.run(sim, wp, newton, request)

        result["ok"] = True
        result["data"] = payload
        # Dropped keywords ride out with every command, not just the ones that
        # build something. A drop is how a Newton API change announces itself,
        # and it is silent everywhere else.
        result["dropped_keywords"] = log.dropped
        result["engine_messages"] = log.records
    except Exception as exc:
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
