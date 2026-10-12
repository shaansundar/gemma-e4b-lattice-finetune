"""
07_select_ckpt — pick the v2 checkpoint by dev-set score only (test benchmarks are never used for selection).
Score = mean of math_dev, excel_dev and agent_dev accuracies from bench_v2/<label>.json.gz reports.

Usage: python colab/07_select_ckpt.py --labels dev-ck200,dev-ck400,dev-final
"""
import argparse, gzip, json, os

OUT_DIR = "/content/drive/MyDrive/gemma-e4b-lattice/bench_v2"
DEV = ["math_dev", "excel_dev", "agent_dev", "agent_dev_think"]  # whichever the reports contain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    best = None
    for l in a.labels.split(","):
        r = json.load(gzip.open(os.path.join(OUT_DIR, f"{l}.json.gz")))["suites"]
        accs = {s: r[s]["acc"] for s in DEV if s in r}
        score = sum(accs.values()) / max(1, len(accs))
        print(l, {k: round(v, 4) for k, v in accs.items()}, "score", round(score, 4))
        if best is None or score > best[1]:
            best = (l, score)
    print("SELECTED", best[0])
    json.dump({"selected": best[0], "score": best[1]}, open(os.path.join(OUT_DIR, "selection.json"), "w"))


if __name__ == "__main__":
    main()
