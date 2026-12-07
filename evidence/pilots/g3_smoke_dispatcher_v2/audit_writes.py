"""Syscall audit for one arm's smoke run (strace -f log).

Fails if the arm's process tree
  (a) mutated any path outside its own data root (open/openat with O_WRONLY,
      O_RDWR, O_CREAT or O_TRUNC; creat; mkdir; rename; unlink; link; symlink;
      truncate), or
  (b) touched ANY path (read or write) under another arm's data root.

Usage: python audit_writes.py <strace_log> <own_root> <other_root> [<other_root> ...]
"""
import os, re, sys

LOG, OWN, OTHERS = sys.argv[1], os.path.realpath(sys.argv[2]), [os.path.realpath(p) for p in sys.argv[3:]]
# Pseudo-files that are not storage.
ALLOW_PREFIX = ("/dev/null", "/dev/tty", "/dev/urandom", "/dev/random", "/proc/", "/sys/")
ANY_PATH = re.compile(r'"(/[^"]*)"')
bad_write, bad_cross, relative, n_mut = [], [], [], 0


def under(p, root):
    return p == root or p.startswith(root + "/")


for line in open(LOG, errors="replace"):
    for p in ANY_PATH.findall(line):
        rp = os.path.normpath(p)
        for o in OTHERS:
            if under(rp, o):
                bad_cross.append(line.strip())
    m = re.match(r"^(\d+)\s+(\w+)\((.*)\)\s*=\s*(-?\d+)", line)
    u = re.match(r"^(\d+)\s+(\w+)\((.*)<unfinished \.\.\.>", line)
    if m:
        pid, sc, args, rc = m.group(1), m.group(2), m.group(3), int(m.group(4))
    elif u:  # result arrives on a later "resumed" line: conservatively treat as success
        pid, sc, args, rc = u.group(1), u.group(2), u.group(3), 0
    else:
        continue
    if sc not in ("openat", "open", "creat", "mkdir", "mkdirat", "rename", "renameat", "renameat2",
                  "unlink", "unlinkat", "link", "linkat", "symlink", "symlinkat", "truncate", "rmdir"):
        continue
    if sc in ("openat", "open") and not re.search(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", args):
        continue
    if rc < 0:
        continue  # failed attempt mutated nothing (still visible in the log)
    # With strace -y a dirfd prints as N</abs/dir>: resolve "rel" against it.
    paths = [os.path.join(d, rel) if d else rel
             for d, rel in re.findall(r'(?:\d+<([^>]*)>,\s*)?"([^"]*)"', args)]
    if not paths:
        continue
    n_mut += 1
    for p in paths:
        if not p.startswith("/"):
            relative.append(line.strip())  # resolved against an untracked cwd: never allowed
            continue
        rp = os.path.normpath(p)
        if rp.startswith(ALLOW_PREFIX) or under(rp, OWN):
            continue
        bad_write.append(line.strip())

print(f"audit {LOG}: successful mutating syscalls={n_mut} outside_root={len(bad_write)} "
      f"cross_arm={len(bad_cross)} relative_path_writes={len(relative)}")
for l in (bad_write + bad_cross + relative)[:40]:
    print("  !", l[:300])
if bad_write or bad_cross or relative:
    print("AUDIT_FAIL")
    sys.exit(1)
print("AUDIT_OK")
