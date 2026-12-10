"""Compare the solvers over the results of corpus_run.py (may still be running).

usage: corpus_report.py <results.jsonl> [--list N]
"""
import argparse
import collections
import json
import math

GOOD = 1e-10   # normwise backward error accepted as solved
BAD = 1e-6     # above this backward error or relative residual an answer is wrong
OURS = ("LeftRightLU", "LeftRightLU-METIS", "SupernodalLU", "SupernodalLDLT", "PointBlockLU",
        "MultifrontalQR", "RobustLU")
REFERENCES = ("PARDISO-LU", "PARDISO-LDLT", "UMFPACK", "KLU", "Eigen-SparseLU", "CHOLMOD")


def classify(row):
    status = row["status"]
    if status in ("ok", "solve_failed"):
        err = row.get("backward")
        err = err if isinstance(err, (int, float)) else math.inf
        res = row.get("residual")
        res = res if isinstance(res, (int, float)) else math.inf
        # a huge x makes the backward error small whatever it is, hence both tests
        if err <= GOOD and res <= BAD:
            return "solved" if status == "ok" else "good_but_flagged"
        if status == "solve_failed":
            return "flagged"
        return "SILENT_WRONG" if max(err, res) > BAD else "inaccurate"
    return status


def total_ms(row):
    return sum(max(row.get(k) or 0, 0) for k in ("analyze_ms", "factor_ms", "solve_ms"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--list", type=int, default=15, help="matrices listed per problem")
    args = ap.parse_args()
    table = collections.defaultdict(dict)
    with open(args.results, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):
                row = json.loads(line)
                table[row["matrix"]][row["solver"]] = row

    solvers = []
    for rows in table.values():
        solvers += [s for s in rows if s not in solvers]
    columns = ("solved", "inaccurate", "SILENT_WRONG", "good_but_flagged", "flagged", "failed", "timeout",
               "oom", "exception", "crash", "load_error")
    print("%d matrices\n" % len(table))
    print("%-22s %6s " % ("solver", "run") + " ".join("%8.8s" % c for c in columns))
    for solver in solvers:
        count = collections.Counter(classify(r[solver]) for r in table.values() if solver in r)
        count.pop("skipped", None)
        print("%-22s %6d " % (solver, sum(count.values())) + " ".join("%8d" % count[c] for c in columns))

    base = "PARDISO-LU"
    print("\nTime (analyze+factor+solve) relative to %s, geometric mean over matrices both solved "
          "and where %s took over 20 ms; below 1 is faster" % (base, base))
    for solver in solvers:
        logs = [math.log(total_ms(r[solver]) / total_ms(r[base])) for r in table.values()
                if solver in r and base in r and classify(r[solver]) == "solved" == classify(r[base])
                and total_ms(r[base]) > 20 and total_ms(r[solver]) > 0]
        if logs:
            print("  %-22s %6.2f  (%d matrices)" % (solver, math.exp(sum(logs) / len(logs)), len(logs)))

    def listing(title, items):
        if items:
            print("\n%s: %d" % (title, len(items)))
            for item in items[:args.list]:
                print("  " + item)

    def describe(row):
        err = row.get("backward")
        text = "%s %s" % (classify(row), "%.1e" % err if isinstance(err, float) else "")
        if row["status"] != "ok":
            text += " [%s] %s" % (row.get("stage", ""), row.get("message", "")[:90])
        return text

    for solver in [s for s in OURS if s in solvers]:
        rows = [(m, r[solver], r) for m, r in table.items() if solver in r]
        listing("%s: crashes and exceptions" % solver,
                ["%s: %s" % (m, describe(x)) for m, x, _ in rows if classify(x) in ("crash", "exception")])
        listing("%s: wrong answer reported as success" % solver,
                ["%s: %s" % (m, describe(x)) for m, x, _ in rows if classify(x) == "SILENT_WRONG"])
        lost = []
        for matrix, mine, others in rows:
            if classify(mine) in ("solved", "good_but_flagged", "skipped", "crash", "exception"):
                continue
            winners = [s for s in REFERENCES if s in others and classify(others[s]) == "solved"]
            if winners:
                lost.append("%s: %s | solved by %s" % (matrix, describe(mine), ", ".join(winners)))
        listing("%s: not solved although a reference solver did" % solver, lost)


if __name__ == "__main__":
    main()
