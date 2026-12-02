"""
make_register.py — run the full test pack and write docs/test_register.csv.

    python3 tests/make_register.py

Format: TC-nn | description | user_story | status (PASS/FAIL)
"""

import csv
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_FILES = [
    "tests/test_fraud_pipeline.py",
    "tests/test_graph_features.py",
    "tests/test_serving_parity.py",
]

result = subprocess.run(
    [sys.executable, "-m", "pytest"] + TEST_FILES + ["-v", "--tb=no"],
    capture_output=True, text=True, cwd=ROOT
)

passed = set(re.findall(r"::(test_tc\w+) PASSED", result.stdout))
failed = set(re.findall(r"::(test_tc\w+) FAILED", result.stdout))
# If -v produced no matches, treat all as PASS when returncode==0
if result.returncode == 0 and not passed:
    passed = set(re.findall(r"::(test_tc\w+)", result.stdout))

# Parse docstrings from all test files
import ast
rows = []
for tf in TEST_FILES:
    src_path = os.path.join(ROOT, tf)
    if not os.path.exists(src_path):
        continue
    src = open(src_path).read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_tc"):
            doc = ast.get_docstring(node) or ""
            parts = [p.strip() for p in doc.split("|")]
            tc   = parts[0] if parts else node.name
            cat  = parts[1] if len(parts) > 1 else ""
            desc = parts[2] if len(parts) > 2 else doc
            name = node.name
            status = "PASS" if name in passed else "FAIL" if name in failed else "SKIP"
            rows.append({"tc_id": tc, "category": cat, "description": desc,
                         "function": name, "status": status})

rows.sort(key=lambda r: r["tc_id"])

out_path = os.path.join(ROOT, "docs", "test_register.csv")
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["tc_id", "category", "description", "function", "status"])
    writer.writeheader()
    writer.writerows(rows)

n_pass = sum(1 for r in rows if r["status"] == "PASS")
n_fail = sum(1 for r in rows if r["status"] == "FAIL")
print(f"Wrote {out_path}  ({n_pass} PASS, {n_fail} FAIL, {len(rows)} total)")
print(result.stdout[-1000:] if result.stdout else "")
if result.stderr:
    print(result.stderr[-500:])
