"""Verify a relayed compact part: per-line CRC32 and the END sha256."""
import hashlib, json, sys, zlib
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
digest, bad, rows = hashlib.sha256(), [], []
end = None
for n, line in enumerate(lines, 1):
    if line.startswith("{"):
        text, _, crc = line.rpartition(line.split()[-1])[0].rstrip(), None, line.split()[-1]
        text = line[: len(line) - len(crc)].rstrip()
        if f"{zlib.crc32(text.encode()):08x}" != crc:
            bad.append(n)
        digest.update(f"{text}\t{crc}\n".encode())
        rows.append(json.loads(text))
    elif line.startswith("END"):
        end = line
print("bad lines:", bad)
print("sha ok:", end is not None and end.endswith(digest.hexdigest()), end)
