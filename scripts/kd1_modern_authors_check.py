import sys, os, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_external_detectors as S
from PIL import Image
from sklearn.metrics import roc_auc_score
name = sys.argv[1]; root = os.path.join(os.environ.get("LRSID_DATA", "data"), "models/_eval_univfd/diffusion_datasets"); N = 200
run, tf = S.build(name, "cuda")
def sc(d):
    fs = sorted(glob.glob(f"{root}/{d}/*/*"))[:N]; out = []
    with torch.no_grad():
        for i in range(0, len(fs), 1 if name in ("aligned","spai") else 8):
            x = torch.stack([tf(Image.open(f).convert("RGB")) for f in fs[i:i+(1 if name in ("aligned","spai") else 8)]]).cuda()
            out.append(run(x).float().cpu().numpy())
    return np.concatenate(out)
real = {d: sc(d) for d in ("laion", "imagenet")}
for f in ("ldm_200", "ldm_200_cfg", "glide_100_27", "dalle", "guided"):
    s = sc(f)
    for r, rs in real.items():
        print(name, f, "vs", r, "AUC=%.3f" % roc_auc_score(np.r_[np.zeros(len(rs)), np.ones(len(s))], np.r_[rs, s]), "mean real %.2f fake %.2f" % (rs.mean(), s.mean()), flush=True)
