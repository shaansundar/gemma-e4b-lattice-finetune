"""Local verify: syntax + manifest + harness smoke. No GPU, no quota. Run: python3 scripts/verify_local.py"""
import py_compile, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = [
    "colab/00_bootstrap.py", "colab/01_dataset.py",
    "colab/02_train_lora_r64_keep_image.py", "colab/03_eval.py", "colab/04_export_gguf.py",
    "data/synthetic_openpyxl_tasks.py", "scripts/verify_local.py",
]
ok = True
for f in files:
    p = os.path.join(ROOT, f)
    try:
        py_compile.compile(p, doraise=True)
        print("OK", f)
    except Exception as e:
        print("FAIL", f, e)
        ok = False
for f in ["data/dataset_manifest.json", "offline-app/tool_schema.json", "mcp.json.snippet"]:
    try:
        json.load(open(os.path.join(ROOT, f)))
        print("OK json", f)
    except Exception as e:
        print("FAIL json", f, e)
        ok = False
# synth generator smoke (20 rows)
sys.path.insert(0, os.path.join(ROOT, "data"))
import tempfile
os.system(f"cd {ROOT} && python3 data/synthetic_openpyxl_tasks.py --n 20 --out /tmp/synth_smoke.jsonl >/dev/null 2>&1")
print("synth smoke:", "OK" if os.path.exists("/tmp/synth_smoke.jsonl") else "FAIL")
# eval harness smoke needs openpyxl; skip gracefully if missing
try:
    import openpyxl  # noqa
    os.system(f"cd {ROOT} && python3 colab/03_eval.py --smoke")
except Exception as e:
    print("openpyxl not installed locally, skipping eval smoke:", e)
print("VERIFY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
