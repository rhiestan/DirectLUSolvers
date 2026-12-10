"""Run every solver of corpus_solvers over a folder of SuiteSparse archives.

Square matrices only, smallest first, one process per (matrix, solver) pair.
Each outcome is appended to <out>/results.jsonl as soon as it is known; a pair
already listed there is not run again, so the sweep can be stopped (Ctrl+C, or
create a file <out>/STOP) and started again with the same command.

usage: corpus_run.py --exe corpus_solvers.exe --matrices DIR --out DIR [options]
       DIR holds <Group>/<Name>.tar.gz
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

INTERRUPTED = (0xC000013A, -2)  # exit codes of a child stopped by Ctrl+C


def main_member(tar, name):
    for member in tar:
        if member.isfile() and member.name.split("/")[-1] == name + ".mtx":
            return member
    raise IOError("no %s.mtx in archive" % name)


def read_header(path):
    name = os.path.basename(path)[:-len(".tar.gz")]
    with tarfile.open(path, "r|gz") as tar:
        stream = tar.extractfile(main_member(tar, name))
        banner = stream.readline().decode("ascii", "replace").lower().split()
        line = stream.readline()
        while line.startswith(b"%") or not line.strip():
            line = stream.readline()
        size = [int(x) for x in line.split()]
    return {"format": banner[2], "field": banner[3], "symmetry": banner[4],
            "rows": size[0], "cols": size[1],
            "entries": size[2] if len(size) > 2 else size[0] * size[1]}


def build_index(matrices, out):
    cache_path = os.path.join(out, "index.json")
    cache = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    found = []
    for group in sorted(os.listdir(matrices)):
        folder = os.path.join(matrices, group)
        if os.path.isdir(folder):
            found += [group + "/" + f[:-7] for f in sorted(os.listdir(folder)) if f.endswith(".tar.gz")]
    new = [k for k in found if k not in cache]
    for i, key in enumerate(new):
        try:
            cache[key] = read_header(os.path.join(matrices, key + ".tar.gz"))
        except Exception as exc:
            print("index: cannot read %s: %s" % (key, exc), flush=True)
        if (i + 1) % 100 == 0 or i + 1 == len(new):
            print("index: %d/%d headers read" % (i + 1, len(new)), flush=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f)
    return {k: cache[k] for k in found if k in cache}


def load_done(path):
    done = set()
    if os.path.isfile(path):
        with open(path, "rb+") as f:
            data = f.read()
            # drop a line cut short by a kill, so appending stays valid
            if data and not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
                data = data[:data.rfind(b"\n") + 1]
        for line in data.decode("utf-8").splitlines():
            row = json.loads(line)
            done.add((row["matrix"], row["solver"]))
    return done


def run_pair(args, binary, solver, env):
    cmd = [args.exe, "run", binary, solver, "--threads", str(args.threads), "--mem-gb", str(args.mem_gb)]
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=args.timeout, env=env)
        out, code = proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out, code = exc.stdout or b"", None
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
    wall = time.monotonic() - start
    if code in INTERRUPTED:
        raise KeyboardInterrupt
    stages = [l.split()[1] for l in out.splitlines() if l.startswith("STAGE ")]
    result = None
    for line in out.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[7:])
    if result is None:
        if code is None:
            result = {"status": "timeout"}
        else:
            result = {"status": "crash", "message": "exit code 0x%08X" % (code & 0xFFFFFFFF)}
    result["stage"] = stages[-1] if stages else "load"
    result["wall_s"] = round(wall, 3)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--matrices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300, help="seconds per (matrix, solver)")
    ap.add_argument("--mem-gb", type=float, default=64)
    ap.add_argument("--solvers", help="comma-separated subset")
    ap.add_argument("--exclude", help="comma-separated solvers to leave out")
    ap.add_argument("--path", action="append", default=[], help="directory to prepend to PATH (DLLs)")
    ap.add_argument("--max-entries", type=float, default=5e8, help="skip matrices with more stored entries")
    ap.add_argument("--pattern", action="store_true", help="include pattern-only matrices (values 1)")
    args = ap.parse_args()
    args.exe = os.path.abspath(args.exe)
    os.makedirs(args.out, exist_ok=True)

    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(args.path + [env["PATH"]])
    env["MKL_THREADING_LAYER"] = "TBB"
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = str(args.threads)

    listing = subprocess.run([args.exe, "list"], capture_output=True, text=True, env=env, check=True)
    solvers = listing.stdout.split()
    if args.solvers:
        solvers = [s for s in solvers if s in args.solvers.split(",")]

    if args.exclude:
        solvers = [s for s in solvers if s not in args.exclude.split(",")]

    index = build_index(args.matrices, args.out)
    todo = [(k, h) for k, h in index.items()
            if h["rows"] == h["cols"] and h["entries"] <= args.max_entries
            and (args.pattern or h["field"] != "pattern")]
    todo.sort(key=lambda kh: (kh[1]["entries"], kh[1]["rows"], kh[0]))

    results_path = os.path.join(args.out, "results.jsonl")
    done = load_done(results_path)
    stop_file = os.path.join(args.out, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)
    work = os.path.join(args.out, "work")
    print("%d square matrices, %d solvers, %d results already present" % (len(todo), len(solvers), len(done)),
          flush=True)

    with open(results_path, "a", encoding="utf-8", newline="\n") as results:
        def record(key, solver, head, result):
            row = {"matrix": key, "solver": solver, "n": head["rows"], "entries": head["entries"],
                   "field": head["field"], "symmetry": head["symmetry"]}
            row.update(result)
            results.write(json.dumps(row) + "\n")
            results.flush()
            os.fsync(results.fileno())

        for number, (key, head) in enumerate(todo, 1):
            missing = [s for s in solvers if (key, s) not in done]
            if not missing:
                continue
            if os.path.exists(stop_file):
                break
            shutil.rmtree(work, ignore_errors=True)
            os.makedirs(work)
            mtx, binary = os.path.join(work, "a.mtx"), os.path.join(work, "a.bin")
            try:
                with tarfile.open(os.path.join(args.matrices, key + ".tar.gz"), "r|gz") as tar:
                    source = tar.extractfile(main_member(tar, key.split("/")[1]))
                    with open(mtx, "wb") as target:
                        shutil.copyfileobj(source, target, 1 << 22)
                proc = subprocess.run([args.exe, "convert", mtx, binary, "--threads", "1",
                                       "--mem-gb", str(args.mem_gb)],
                                      capture_output=True, text=True, errors="replace",
                                      timeout=max(args.timeout, 3600), env=env)
                if proc.returncode in INTERRUPTED:
                    raise KeyboardInterrupt
                problem = None if proc.returncode == 0 else proc.stderr.strip()[-300:]
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                problem = "%s: %s" % (type(exc).__name__, exc)
            if problem is not None:
                print("[%d/%d] %s: LOAD ERROR %s" % (number, len(todo), key, problem), flush=True)
                for solver in missing:
                    record(key, solver, head, {"status": "load_error", "message": problem})
                continue
            os.remove(mtx)
            summary = []
            for solver in missing:
                if os.path.exists(stop_file):
                    break
                result = run_pair(args, binary, solver, env)
                record(key, solver, head, result)
                if result["status"] != "skipped":
                    err = result.get("backward")
                    shown = "%.0e" % err if isinstance(err, float) and result["status"] == "ok" else result["status"]
                    summary.append("%s=%s" % (solver, shown))
            print("[%d/%d] %s n=%d nnz=%d  %s" % (number, len(todo), key, head["rows"], head["entries"],
                                                 " ".join(summary)), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    print("stopped on request" if os.path.exists(stop_file) else "sweep complete", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; run the same command to continue")
        sys.exit(130)
