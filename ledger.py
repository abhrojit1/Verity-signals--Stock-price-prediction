import hashlib
import json
import os
from datetime import datetime, timezone
GENESIS = "0" * 64
def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
def _digest(entry_without_hash):
    return hashlib.sha256(_canonical(entry_without_hash).encode("utf-8")).hexdigest()
class HashChainLedger:
    def __init__(self, path):
        self.path = path
        entries = self.entries()
        self._seq = len(entries)
        self._last_hash = entries[-1]["hash"] if entries else GENESIS
    def entries(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    def head(self):
        return self._last_hash
    def append(self, record, fsync=True):
        entry = {
            "seq": self._seq,
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prev_hash": self._last_hash,
            "record": record,
        }
        entry["hash"] = _digest(entry)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(_canonical(entry) + "\n")
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        self._seq += 1
        self._last_hash = entry["hash"]
        return entry
    def verify(self, expected_head=None):
        prev = GENESIS
        entries = self.entries()
        for i, e in enumerate(entries):
            if e.get("seq") != i:
                return False, f"entry {i}: sequence number is {e.get('seq')} (entry missing or reordered?)"
            if e.get("prev_hash") != prev:
                return False, f"entry {i}: prev_hash does not match entry {i - 1}"
            body = {k: v for k, v in e.items() if k != "hash"}
            if _digest(body) != e.get("hash"):
                return False, f"entry {i}: contents were modified (hash mismatch)"
            prev = e["hash"]
        if expected_head is not None and expected_head != prev:
            return False, "chain is internally consistent but its head does not match the published anchor"
        return True, f"{len(entries)} entries verified. head = {prev[:16]}..."
