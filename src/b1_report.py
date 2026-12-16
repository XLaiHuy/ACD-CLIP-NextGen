"""Side-by-side percentage-point deltas for the locked B-1 protocol."""
import csv
import json
import statistics
from pathlib import Path

from src.config import MEDICAL_3_IMAGE_TEST, MEDICAL_6_LOCKED_TEST
from src.train import _atomic_write_text

REF = Path(__file__).resolve().parents[1]/"references"
ALIASES = dict(zip(MEDICAL_6_LOCKED_TEST, ("BrainMRI","Liver CT","Retina OCT",
                                        "CVC-ClinicDB","CVC-ColonDB","Colon-Kvasir")))
ALIASES["MVTec"] = "MVTec"


def summarize(rows, agnostic, smoke=False):
    result = {}
    for r in rows:
        if ("domain_agnostic" in r["run_id"]) != agnostic:
            continue
        ds = r["target_dataset"]
        for rule,level in (("cls_only","pixel"),("hybrid","image")):
            if rule == r["score_rule"] and (level=="pixel" or ds in MEDICAL_3_IMAGE_TEST):
                result[ds,level] = tuple(r["metrics"][level+"_"+k] for k in ("auroc","ap"))
    if not smoke:
        for name,group,level in (("Med-6",MEDICAL_6_LOCKED_TEST,"pixel"),
                                 ("Med-3",MEDICAL_3_IMAGE_TEST,"image")):
            result[name,level] = tuple(statistics.mean(result[d,level][i] for d in group) for i in (0,1))
    return result


def read(folder):
    return list(map(json.loads,(folder/"runs.jsonl").read_text().splitlines()))


def comparison(root, home, budgets, smoke):
    lines = ["# B-1 · AUROC / AP (%) · core primary, posthoc_peer secondary",
             "Published N=2 is the primary target. Deltas in percentage points. B-0.5 uses E20 core."]
    if smoke:
        lines.append("SMOKE ONLY — subset; benchmark deltas withheld.")
    with (REF/"published_reference_registry.csv").open() as f:
        published = {(r["dataset"],r["level"]):(float(r["auc"]), float(r["ap"]))
                     for r in csv.DictReader(f) if r["method"]=="ACD-CLIP (N=2)"}
    reference = {(ds,lev):published[name,lev] for ds,name in ALIASES.items()
                 for lev in ("pixel","image") if (name,lev) in published}
    reference["Med-6","pixel"] = (92.32,46.78)
    reference["Med-3","image"] = (77.90,79.00)
    b0 = json.loads((REF/"b0_e20.json").read_text())
    b05 = read(home/"outputs_b05_v12_e20_s0/e20_core")
    for ag in (False, True):
        refs = (reference,summarize(b0,ag),summarize(b05,ag))
        lines += ["", "## "+("Domain-agnostic" if ag else "Domain ACD"),
                  "|Model|Epoch|Arm|Dataset|AUROC / AP|Published N=2|Δ vs Published N=2|Δ vs B-0 E20|Δ vs B-0.5 E20|",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arch in budgets:
            for epoch in (12,20):
                for arm in ("core","posthoc_peer"):
                    metrics = summarize(read(root/arch/f"e{epoch}_{arm}"),ag,smoke)
                    for key,pair in metrics.items():
                        if smoke:
                            continue
                        cells = [arch,str(epoch),arm," ".join(key)]
                        cells.extend(" / ".join(f"{v:.2f}" for v in values) for values in (pair,reference[key]))
                        for ref in refs:
                            cells.append(" / ".join(f"{a-b:+.2f}" for a,b in zip(pair,ref[key])))
                        lines.append("|"+"|".join(cells)+"|")
    _atomic_write_text("\n".join(lines)+"\n",root/"comparison_3archs.md")
