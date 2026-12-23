"""Adapt the phone crop verifier using reviewed local desk annotations."""
import json
import cv2
import numpy as np
from surveillance.paths import DATA, MODELS, REPORTS
from surveillance.phone import encode
from surveillance.train_phone import extract, fit, evaluate


def reviewed(root):
    net = cv2.dnn.readNet(str(MODELS / "features.onnx"))
    rows, targets = [], []
    labels = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    for name, groups in labels.items():
        path = root / name
        if path.resolve().parent != root.resolve():
            raise ValueError("Expected a local training crop")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Missing training crop")
        h,w = image.shape[:2]
        boxes = []
        for label, group in enumerate(("equipment", "phone")):
            for x,y,bw,bh in groups[group]:
                if min(x,y)<0 or min(bw,bh)<4 or x+bw>w or y+bh>h:
                    raise ValueError("Annotation outside image")
                boxes.append([x,y,bw,bh])
                targets.append(label)
        for mirrored in (False, True):
            pixels = cv2.flip(image,1) if mirrored else image
            rects = [[w-x-bw,y,bw,bh] for x,y,bw,bh in boxes] if mirrored else boxes
            rows.extend(encode(net,pixels,rects))
        targets.extend(targets[-len(boxes):] if boxes else [])
    if set(targets) != {0,1}:
        raise ValueError("Need reviewed phone and equipment examples")
    return np.asarray(rows), np.asarray(targets)


def train():
    cv2.setNumThreads(1)
    local, labels = reviewed(DATA / "cache" / "sap_training")
    print("Reviewed equipment and phones", np.bincount(labels)//2, flush=True)
    x,y,val,test,fresh = extract(False)
    with np.load(MODELS / "phone.npz") as archive:
        base = dict(archive)
    adapted = fit(np.vstack((x,local)),np.concatenate((y,labels)))
    # Mix the adapted weights with the baseline. Select only on validation
    # images, keeping the original threshold and false-positive budget.
    def mix(alpha):
        return dict(base, **{k:(1-alpha)*base[k]+alpha*adapted[k] for k in ("weights","bias")})
    def counts(model):
        scores = local @ model["weights"] + model["bias"]
        present = scores >= model["threshold"]
        return [int(np.sum(present & (labels==i))) for i in (0,1)]
    reference = evaluate(val,base)
    choices = []
    for alpha in np.arange(0,1.01,.1):
        model = mix(alpha)
        result = evaluate(val,model)
        if result["flagged_negatives"] <= reference["flagged_negatives"] and result["box_f1"] >= reference["box_f1"]:
            fp,tp = counts(model)
            choices.append((result["flagged_positives"],tp-fp,alpha))
    alpha = max(choices)[2]
    model = mix(alpha)
    report = dict(blend=alpha, training_counts=np.bincount(labels).tolist(),
                  training_predictions=[counts(base),counts(model)])
    for name,records in (("validation",val),("test",test),("fresh",fresh)):
        report[name] = {key:evaluate(records,m) for key,m in (("base",base),("room",model))}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phone_room.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if not alpha:
        raise SystemExit("No validated adaptation. Keeping original weights.")
    path = MODELS / "phone_room.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp,**model)
    temp.replace(path)


if __name__ == "__main__":
    train()
