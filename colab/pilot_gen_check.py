# Pilot sanity: load base + pilot LoRA, sample a few prompts (temp=1.0 top_p=0.95 top_k=64), score what we can.
import re, sys, torch, transformers
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoProcessor
sys.path.insert(0, "/content/repo/colab")
eval_mod = __import__("03_eval")

MODEL_ID, ADAPTER = "google/gemma-4-E4B-it", "/content/drive/MyDrive/gemma-e4b-lattice/ckpts/pilot-r64"
SYSTEM = "You are a spreadsheet expert. Use formulas not hardcoded results. Prefer INDEX/MATCH for LibreOffice-safe tasks; tag modern Excel (XLOOKUP/LET/LAMBDA/FILTER) separately. Arial, $#,##0, percents as fractions."
proc = AutoProcessor.from_pretrained(MODEL_ID)
model = transformers.AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).eval()

def gen(prompt, max_new=512):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    ids = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=True, temperature=1.0, top_p=0.95, top_k=64)
    return proc.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

def last_num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.split("####")[-1])
    return m[-1].replace(",", "").rstrip(".") if m else None

test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(5))
hits = 0
for r in test:
    out = gen("Solve step by step: " + r["question"])
    ok = last_num(out) == last_num(r["answer"])
    hits += ok
    print(f"GSM8K gold={last_num(r['answer'])} pred={last_num(out)} ok={ok}")
print(f"GSM8K exact-match: {hits}/5")

f = gen("Table in A1:C100 (A=Year, B=Region, C=Sales). Give the formula for total Sales where Year>=2024 and Region is East. Formula only plus one-line explanation.", 128)
print("FORMULA:", f.strip()[:300])
print("  recalc-safe:", eval_mod.check_formula_recalc_safe(f))

code = gen("Write openpyxl Python that creates a workbook with headers Item/Amount in A1:B1, 8 rows of numbers in B2:B9, a total in B10 using a =SUM formula (not hardcoded), and saves to /tmp/out.xlsx. Output only code.", 512)
m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
print("OPENPYXL exec:", eval_mod.exec_openpyxl_snippet(m.group(1) if m else code))
