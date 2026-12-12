"""B26 addendum 04 guard: between two versions of paper/numbers.tex only official-validation macros may change.

  python3 paper/scripts/check_offval_only.py OLD_numbers.tex NEW_numbers.tex

Allowed to change: \\OffVal* (Table 3 cells, the returned-submission count, the scan count). Anything else changing,
appearing or disappearing is a failure (exit 1).
"""
import re
import sys

ALLOWED = re.compile(r"^OffVal")


def macros(path):
    out = {}
    for line in open(path):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main():
    a, b = macros(sys.argv[1]), macros(sys.argv[2])
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    bad = [k for k in changed if not ALLOWED.match(k)]
    for k in changed:
        print(f"{'ALLOWED' if ALLOWED.match(k) else 'NOT ALLOWED'}  {k}: {a.get(k)} -> {b.get(k)}")
    print(f"{len(changed)} macro(s) changed, {len(bad)} not allowed -> {'PASSED' if not bad else 'FAILED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
