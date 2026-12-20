import csv
import filecmp
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_web_app_copies_match_the_library():
    # the web app is deployed without the metaforge package; scripts/export_web_model.py copies these
    for name in ("strength_edge.py", "phase.py"):
        src = os.path.join(ROOT, "metaforge", name)
        dst = os.path.join(ROOT, "MetaForge-Web", "metaforge_core", name)
        assert os.path.exists(dst), f"run scripts/export_web_model.py ({name} missing)"
        assert filecmp.cmp(src, dst, shallow=False), f"{name} differs; rerun scripts/export_web_model.py"


def test_web_app_candidate_is_the_pick_of_the_design_search():
    """It is the pick of scripts/design_nsga2.py (VEC 4.5 to 4.6, closest to an alloy tested hot) in whole percentages."""
    with open(os.path.join(ROOT, "MetaForge-Web", "templates", "index.html"), encoding="utf-8") as f:
        comp = re.search(r"my design candidate\)', comp: \{([^}]*)\}", f.read()).group(1)
    shown = {e: float(x) for e, x in re.findall(r"([A-Z][a-z]?): ([\d.]+)", comp)}
    with open(os.path.join(ROOT, "results", "design_pareto.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if 4.5 < float(r["VEC"]) < 4.6]
    pick = min(rows, key=lambda r: float(r["doa_hot_dist"]))["alloy"]
    found = {e: float(x) for e, x in re.findall(r"([A-Z][a-z]?)([\d.]+)", pick)}
    assert sum(shown.values()) == 100 and shown.keys() == found.keys()
    assert all(abs(shown[e] - found[e]) <= 1 for e in shown), f"the search now picks {pick}"
