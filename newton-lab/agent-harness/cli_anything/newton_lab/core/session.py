"""Command history for the REPL, saved to disk.

Deliberately not undo/redo. Nothing this CLI does mutates anything - it builds
a throwaway model in a throwaway process and reports numbers - so there is no
state to roll back. What IS worth keeping is the sequence of measurements,
because a single run on this engine answers almost nothing and the answer is
usually the DIFFERENCE between two of them.
"""

import json
import os
import time

MAX_ENTRIES = 200


class Entry:
    def __init__(self, command, args, result, when=None):
        self.command = command
        self.args = args
        self.result = result
        self.when = when or time.time()

    def to_dict(self):
        return {"command": self.command, "args": self.args,
                "result": self.result, "when": self.when}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("command", ""), data.get("args", {}),
                   data.get("result", {}), data.get("when"))


class Session:
    def __init__(self, session_file=None):
        self.session_file = session_file or os.path.join(
            os.path.expanduser("~"), ".cli-anything-newton-lab", "session.json")
        self.entries = []
        self.load()

    def record(self, command, args, result):
        self.entries.append(Entry(command, args, result))
        del self.entries[:-MAX_ENTRIES]
        self.save()

    def history(self, limit=20):
        return [e.to_dict() for e in self.entries[-limit:]]

    def status(self):
        return {
            "entries": len(self.entries),
            "session_file": self.session_file,
            "last": self.entries[-1].command if self.entries else None,
        }

    def clear(self):
        self.entries = []
        self.save()

    def load(self):
        try:
            with open(self.session_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return
        self.entries = [Entry.from_dict(e) for e in data.get("entries", [])]

    def save(self):
        os.makedirs(os.path.dirname(self.session_file), exist_ok=True)
        # Written to a sibling and renamed: a half-written session file is
        # unreadable, and losing the history to a crash mid-write would be a
        # silly way to lose a measurement sequence.
        staged = self.session_file + ".writing"
        with open(staged, "w", encoding="utf-8") as fh:
            json.dump({"entries": [e.to_dict() for e in self.entries]}, fh,
                      indent=2, default=str)
        os.replace(staged, self.session_file)
