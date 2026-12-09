import sys, shutil, os, importlib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

all_ok = True


def check(name, passed, fix=""):
    global all_ok
    all_ok &= bool(passed)
    print(("✅ " if passed else "❌ ") + name + ("" if passed else f"  →  {fix}"))


# 1. Python version
check(
    f"Python {sys.version.split()[0]} (need 3.11+)",
    sys.version_info[:2] >= (3, 11),
    "install Python 3.11 or newer",
)

# 2. Packages (import name differs from pip name for some)
pkgs = {
    "sklearn": "scikit-learn",
    "spacy": "spacy",
    "pandas": "pandas",
    "z3": "z3-solver",
    "pyswip": "pyswip",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
}
for mod, pipname in pkgs.items():
    try:
        importlib.import_module(mod)
        check(pipname, True)
    except Exception as e:
        check(pipname, False, f"pip install {pipname}  ({type(e).__name__})")

# 3. spaCy model
try:
    import spacy

    spacy.load("en_core_web_sm")
    check("spaCy en_core_web_sm", True)
except Exception:
    check("spaCy en_core_web_sm", False, "python -m spacy download en_core_web_sm")

# 4. SWI-Prolog installed + on PATH
check(
    "SWI-Prolog (swipl on PATH)",
    shutil.which("swipl"),
    "install SWI-Prolog (64-bit) and add it to PATH",
)

# 5. pyswip actually talks to Prolog
try:
    from pyswip import Prolog

    p = Prolog()
    p.assertz("parent(tom, bob)")
    check("pyswip query works", list(p.query("parent(tom, X)"))[0]["X"] == "bob")
except Exception as e:
    check("pyswip query works", False, f"{type(e).__name__}: {e}")

# 6. Z3 actually solves
try:
    from z3 import Int, Solver, sat

    s = Solver()
    x = Int("x")
    s.add(x > 3, x < 5)
    check("Z3 solves a toy problem", s.check() == sat and s.model()[x].as_long() == 4)
except Exception as e:
    check("Z3 solves a toy problem", False, str(e))

# 7. Repo folders
for d in ["data", "src", "experiments", "notebooks", "docs"]:
    check(f"folder {d}/", os.path.isdir(d), f"mkdir {d}")

# 8. Git + LLM key
check("git installed", shutil.which("git"), "install git")
has_key = any(os.getenv(k) for k in ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
check(
    "Gemini API key env var set",
    has_key,
    "set GEMINI_API_KEY (or GOOGLE_API_KEY) in your env",
)

print("\n🎉 Week 1 setup complete!" if all_ok else "\n⚠️ Fix the ❌ items, then rerun.")
