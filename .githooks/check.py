"""Check the index or outgoing commits locally, without printing their contents."""

from pathlib import Path
import re
import shutil
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def stop(reason):
    sys.exit("Public repo check failed. " + reason)


local = Path(git("rev-parse", "--git-path", "tools/gitleaks").decode().strip())
scanner = str(local.resolve()) if local.is_file() else shutil.which("gitleaks")
if not scanner:
    stop("Install Gitleaks before publishing.")

# The existing screenshot was reviewed manually. Review replacements separately.
PREVIEW = "ac4da20d6e3b3ffd04f562e9b50fa3abcbbb3ca0"
TEXT_FILES = {".gitignore", "LICENSE", "requirements.txt",
              ".githooks/pre-commit", ".githooks/pre-push"}
PERSONAL = re.compile(
    rb"(?i)(?:/(?:Users|home)/|[a-z]:[\\/]Users[\\/]|"
    rb"[\w.+-]+@(?!(?:users\.noreply\.)?github\.com\b)[\w.-]+\.[a-z]{2,})"
)


def scan(data):
    if b"\x00" in data or PERSONAL.search(data):
        stop("Check for binary data, email addresses or local home paths.")
    result = subprocess.run(
        [scanner, "stdin", "--no-banner", "--redact", "--log-level", "error",
         "--ignore-gitleaks-allow"], input=data,
    )
    if result.returncode:
        stop("Gitleaks flagged a possible secret or could not complete the scan.")


def check_tree(tree, scan_queue, seen):
    # Read the actual Git objects, including files force-added despite .gitignore.
    for entry in git("ls-tree", "-rz", tree).split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        path = name.decode()
        if kind != "blob" or mode not in ("100644", "100755"):
            stop("Links and submodules require review.")
        if path == "preview.png" and oid == PREVIEW:
            continue
        if path not in TEXT_FILES and Path(path).suffix not in {".py", ".md"}:
            stop("Unexpected file type. Review the staged file list.")
        if re.search(r"(?i)(^|/)(\.env|\.streamlit|private|data|exports|backups)|"
                     r"credential|secret|token|watchlist|portfolio|journal|account", path):
            stop("A filename looks private. Review the staged file list.")
        scan_queue.append(name)
        if oid not in seen:
            if int(git("cat-file", "-s", oid)) > 512 * 1024:
                stop("Review files larger than 512 KiB separately.")
            scan_queue.append(git("cat-file", "blob", oid))
            seen.add(oid)


scan_queue = []
seen = set()
if sys.argv[1] == "staged":
    check_tree(git("write-tree").decode().strip(), scan_queue, seen)
    for role in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        scan_queue.append(git("var", role))
elif sys.argv[1] == "push":
    for line in sys.stdin:
        _, tip, ref, base = line.split()
        if not tip.strip("0"):
            continue
        if git("cat-file", "-t", tip).strip() == b"tag":
            scan_queue.append(git("cat-file", "tag", tip))
        if git("cat-file", "-t", tip + "^{}").strip() != b"commit":
            stop("Only publish branches and tags pointing to commits.")
        rev = base + ".." + tip if base.strip("0") else tip
        for commit in git("rev-list", rev).decode().splitlines():
            scan_queue.append(git("show", "-s", "--format=%an %ae %cn %ce %B", commit))
            check_tree(commit, scan_queue, seen)
        scan_queue.append(ref.encode())
else:
    stop("Unknown check mode.")

if scan_queue:
    scan(b"\n".join(scan_queue))
