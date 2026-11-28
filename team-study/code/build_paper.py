"""Build the English learning paper with XeLaTeX and stable references."""

from pathlib import Path
import shutil
import subprocess


PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT / "paper"
BUILD = PROJECT / "_build" / "latex"
JOB = "APMCM-2026-A-study"


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    options = [
        "xelatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
        "-output-directory=../_build/latex", f"-jobname={JOB}", "main.tex",
    ]
    for attempt in range(1, 4):
        output_path = BUILD / f"pass-{attempt}.log"
        with output_path.open("wb") as output:
            result = subprocess.run(options, cwd=PAPER, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = output_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit("\n".join([f"XeLaTeX pass {attempt} failed.", *tail]))

    log = (BUILD / f"{JOB}.log").read_text(encoding="utf-8", errors="replace")
    blocking = ("There were undefined references", "multiply-defined labels", "Missing character", "Overfull ")
    problems = [line for line in log.splitlines() if any(marker in line for marker in blocking)]
    if problems:
        raise SystemExit("\n".join(["XeLaTeX requires attention.", *problems]))

    target = PAPER / f"{JOB}.pdf"
    shutil.copyfile(BUILD / f"{JOB}.pdf", target)
    print(target)


if __name__ == "__main__":
    main()
