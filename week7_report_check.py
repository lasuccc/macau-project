"""Checks report_draft.md and slide_outline.md for leftovers. Exit code 1 if anything fails."""
import os
import sys

bad = []
def check(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text)
    if not ok:
        bad.append(text)

for fn in ["pairing_audit_week7.md", "report_draft.md", "slide_outline.md", "progress_week7.md", "alignment_audit.md"]:
    check(os.path.exists(fn), f"{fn} exists")
if os.path.exists("report_draft.md"):
    t = open("report_draft.md").read()
    left = [i + 1 for i, l in enumerate(t.splitlines()) if "___" in l]
    check(not left, "no ___ placeholders left in report_draft.md" + (f" (lines {left[:10]})" if left else ""))
    check("\u2014" not in t, "no em dashes in report_draft.md")
    for h in ["Research question", "Dataset and audit", "Windows and exclusions", "Features", "Participant splits", "Methods",
              "Validation selection", "Main results", "Personalization", "Input comparison", "Limitations", "Completed versus proposed"]:
        check(h.lower() in t.lower(), f"section present: {h}")
    check("29.2%" in t and "omitted" in t.lower(), "the omitted matched comparison and its reason are stated")
if os.path.exists("slide_outline.md"):
    check("\u2014" not in open("slide_outline.md").read(), "no em dashes in slide_outline.md")
print("\nALL CHECKS PASSED" if not bad else f"\n{len(bad)} CHECK(S) FAILED")
sys.exit(1 if bad else 0)
