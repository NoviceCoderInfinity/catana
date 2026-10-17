"""Build a submission zip from an agent directory.

    python tools/package.py agents/e3 --name sub2_e3

Copies the agent directory with symlinks resolved (shared core files become real files), refuses
compiled files, runs 2 official-harness games against F from the packaged copy (the same check the
organisers run before scoring), and writes submissions/<name>.zip.
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.environ.get("CATAN_KIT") or next(
    (p for p in (os.path.expanduser("~/Code/catan-hackathon-agent"), os.path.expanduser("~/catan-agent-hackathon"))
     if os.path.isdir(p)), None)
BANNED = (".so", ".pyd", ".dylib", ".dll", ".exe", ".pyc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent_dir")
    ap.add_argument("--name", required=True)
    ap.add_argument("--games", type=int, default=2)
    args = ap.parse_args()

    src = os.path.abspath(args.agent_dir)
    out = os.path.join(ROOT, "submissions", args.name)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    bad = [f for d, _, fs in os.walk(out) for f in fs if f.endswith(BANNED)]
    assert not bad, f"compiled files not allowed: {bad}"
    assert os.path.exists(os.path.join(out, "agent.py")), "agent.py missing"

    cmd = [sys.executable, "-m", "catan_kit.evaluate", "--a", os.path.join(out, "agent.py"),
           "--b", os.path.join(KIT, "examples", "f_agent.py"), "--games", str(args.games)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=KIT, capture_output=True, text=True, env=env)
    shutil.rmtree(os.path.join(out, "__pycache__"), ignore_errors=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0, "official harness failed"
    assert " errors                   0" in r.stdout or "A errors                   0" in r.stdout, "agent errors"

    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for d, dirs, fs in os.walk(out):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in fs:
                if f.endswith(BANNED):
                    continue
                p = os.path.join(d, f)
                z.write(p, os.path.relpath(p, out))
    size = os.path.getsize(zpath)
    assert size < 100 * 1024 * 1024
    print(f"wrote {zpath} ({size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
