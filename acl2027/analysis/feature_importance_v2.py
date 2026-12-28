"""Run macabeu/runs/analyze_feature_importance.py on the ACL 2027 (v2) policies:
offline = models_train/, online = policies saved by the v2 attack-split runs (seed 0)."""
import os, sys, runpy
os.chdir(os.path.expanduser("~/macabeu")); sys.path.insert(0, os.getcwd())
import runs.analyze_feature_importance as fi
T = os.path.expanduser("~/projects/acl2027/table1/s0/macabeu")
fi.POLICY_PATTERNS = {
    "offline": os.getcwd() + "/models_train/{task}_{victim}.pth",
    "oracle": T + "/oracle_q/online_model_{task}_{victim}_*.pth",
    "est_hard": T + "/mv7_q/online_model_{task}_{victim}_*.pth",
}
sys.argv = ["fi", "--data_root", "../BODEGA/data", "--macabeu_root", "/",
            "--out", os.path.expanduser("~/projects/acl2027/paper_tables/feature_importance_v2.csv")]
fi.main()
