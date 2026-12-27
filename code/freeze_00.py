"""freeze_00.py -- checksum every base (00) table and file -> data/FROZEN_00.tsv.
Injected tables record the table hash they were built from; `--check` reports any 00 table changed since the freeze."""
import hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "single_rule_violation"
OUT = ROOT.parent / "FROZEN_00.tsv"


def tables(path):
    cur, buf = None, []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("#"):
            if cur is not None:
                yield cur, "\n".join(buf).strip()
            cur, buf = line.lstrip("#").strip(), []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        yield cur, "\n".join(buf).strip()


def table_hash(title, body):
    return hashlib.sha256((title + "\n" + body).encode("utf-8")).hexdigest()[:16]


def rows():
    out = []
    for s in ("BS", "CF", "SE", "SI"):
        f = ROOT / f"{s}_data" / f"{s}-00.md"
        out.append(("FILE", s, "", hashlib.sha256(f.read_bytes()).hexdigest()))
        for k, (t, b) in enumerate(tables(f), 1):
            out.append(("TABLE", s, f"{k}\t{t}", table_hash(t, b)))
    return out


if __name__ == "__main__":
    cur = rows()
    lines = ["kind\tstmt\tidx\ttitle\tsha"] + [f"{a}\t{b}\t{c}\t{h}" if c else f"{a}\t{b}\t\t\t{h}" for a, b, c, h in cur]
    if "--check" in sys.argv:
        old = set(OUT.read_text(encoding="utf-8").splitlines())
        diff = sorted(set(lines) ^ old)
        print("unchanged since freeze" if not diff else f"{len(diff)} lines differ:\n" + "\n".join(diff))
        sys.exit(1 if diff else 0)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"froze {sum(1 for r in cur if r[0] == 'TABLE')} tables -> {OUT}")
