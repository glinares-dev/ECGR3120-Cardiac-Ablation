# ECGR 3120 project | Geovany Linares
"""Reproduce the ECGR 3120 simulation and record the output of each step."""

import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STEPS = [
    ("Acceptance tests", ["-m", "pytest", "-q"]),
    ("M1 - Navigation field", ["scripts/m1_navigation_field.py"]),
    ("M2 - Catheter steering", ["scripts/m2_steering.py"]),
    ("M3 - Coil budget", ["scripts/m3_coil_budget.py"]),
    ("M4 - Tissue conduction", ["scripts/m4_tissue.py"]),
    ("M5 - System design", ["scripts/m5_system.py"]),
    ("Field and steering validation", ["scripts/field_validation.py"]),
    ("Coil budget validation", ["scripts/budget_validation.py"]),
    ("Grid and interface validation", ["scripts/grid_validation.py"]),
    ("Working-volume check", ["scripts/working_volume_check.py"]),
    ("100 ms field slew", ["scripts/slew_voltage.py"]),
    ("Decision figures", ["scripts/decision_figures.py"]),
]


def main():
    RESULTS.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                       MPLBACKEND="Agg", EMLAB_IMPL="student",
                       PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    log_path = RESULTS / "run_log.txt"
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        for name, args in STEPS:
            heading = f"\n{name}\n$ python {' '.join(args)}"
            print(heading, flush=True)
            print(heading, file=log)
            lines = []
            with subprocess.Popen(
                [sys.executable, *args], cwd=ROOT, env=environment,
                encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as process:
                for line in process.stdout:
                    line = line.replace(str(ROOT) + os.sep, "")
                    print(line, end="", flush=True)
                    log.write(line)
                    lines.append(line)
            if process.returncode:
                message = f"Stopped at {name} (exit code {process.returncode}). See results/run_log.txt."
                print(message, flush=True)
                print(message, file=log)
                return process.returncode
            if args == ["-m", "pytest", "-q"]:
                (RESULTS / "acceptance.txt").write_text("".join(lines), encoding="utf-8")
            elif args == ["scripts/m5_system.py"]:
                (RESULTS / "m5_system.txt").write_text("".join(lines), encoding="utf-8")
            log.flush()
        elapsed = time.perf_counter() - started
        message = f"\nCompleted all {len(STEPS)} steps in {elapsed:.0f} s. See figures/ and results/."
        print(message, flush=True)
        print(message, file=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
