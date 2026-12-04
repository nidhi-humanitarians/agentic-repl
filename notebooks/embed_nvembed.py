# Run on Kaggle: Accelerator "GPU T4 x2", Internet on. Upload the texts file as a PRIVATE dataset.
# 1. First cell (then restart the kernel: Run > Restart):
#      !pip install -q transformers==4.45.2 einops datasets accelerate
# 2. Second cell: paste this whole file and run it.
# 3. Download /kaggle/working/musique_val_tune_nvembed.npz
#
# It saves its progress, so if the session stops, run it again in the same session.
import glob
import hashlib
import json
import os

import numpy as np
import torch
import transformers
from transformers import AutoModel

MODEL, REVISION = "nvidia/NV-Embed-v2", "3fa59658547db50a1e8e3346cf057fd0c77ed6ef"
INSTRUCTION = "Given a question, retrieve relevant documents that best answer the question."
MAX_LENGTH, BATCH, CHUNK = 2048, 8, 512
OUT, WORK = "/kaggle/working/musique_val_tune_nvembed.npz", "/kaggle/working/parts"

assert transformers.__version__ == "4.45.2", "install transformers 4.45.2, then restart the kernel"
assert torch.cuda.device_count() >= 2, "choose the accelerator 'GPU T4 x2'"
found = glob.glob("/kaggle/input/**/*_tune_texts.jsonl", recursive=True)
assert len(found) == 1, f"expected one texts file, found {found}"
rows = [json.loads(line) for line in open(found[0], encoding="utf-8")]
hashes = [hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in rows]
run = hashlib.sha256("".join(hashes).encode()).hexdigest()[:12]
os.makedirs(WORK, exist_ok=True)
print(len(rows), "texts")

model = AutoModel.from_pretrained(MODEL, revision=REVISION, code_revision=REVISION, trust_remote_code=True,
                                  torch_dtype=torch.float16, device_map="auto")
model.eval()


def embed(texts, instruction, batch=BATCH):
    prompt = f"Instruct: {instruction}\nQuery: " if instruction else ""
    try:
        with torch.no_grad():
            v = model.encode(prompts=texts, instruction=prompt, max_length=MAX_LENGTH)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(texts) == 1:
            raise
        h = len(texts) // 2
        return np.concatenate([embed(texts[:h], instruction), embed(texts[h:], instruction)])
    v = v.float().cpu().numpy()
    if not np.isfinite(v).all():
        raise RuntimeError("the model produced invalid numbers; stop and report this")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# a quick check that the model works before the long run
q = embed(["Who painted the Mona Lisa?"], INSTRUCTION)
p = embed(["Mona Lisa\nThe Mona Lisa is a portrait painted by Leonardo da Vinci.",
           "Soil\nSoil is a mixture of minerals, organic matter, gases and water."], "")
s = (q @ p.T)[0]
print("check:", s)
assert s[0] > s[1] + 0.1, "the sanity check failed; stop and report this"

# longest first, so a memory problem shows up at once; questions and passages never share a batch
order = sorted(range(len(rows)), key=lambda i: (rows[i]["kind"], -len(rows[i]["text"])))
vectors = None
for a in range(0, len(order), CHUNK):
    part = f"{WORK}/{run}_{a}.npy"
    idx = order[a:a + CHUNK]
    if os.path.exists(part):
        got = np.load(part)
    else:
        pieces = []
        for kind in ("passage", "question"):
            ids = [i for i in idx if rows[i]["kind"] == kind]
            for b in range(0, len(ids), BATCH):
                pieces.append(embed([rows[i]["text"] for i in ids[b:b + BATCH]],
                                    INSTRUCTION if kind == "question" else ""))
        got = np.concatenate(pieces)
        np.save(part + ".tmp.npy", got)
        os.replace(part + ".tmp.npy", part)
    if vectors is None:
        vectors = np.zeros((len(rows), got.shape[1]), dtype=np.float32)
    vectors[idx] = got
    print(f"{min(a + CHUNK, len(order))}/{len(order)}", flush=True)

meta = {"model": MODEL, "revision": REVISION, "instruction": INSTRUCTION, "max_length": MAX_LENGTH,
        "dtype": "float16", "transformers": transformers.__version__, "torch": torch.__version__}
np.savez(OUT, vectors=vectors.astype(np.float16), ids=np.array([r["id"] for r in rows]),
         kinds=np.array([r["kind"] for r in rows]), hashes=np.array(hashes), meta=np.array(json.dumps(meta)))
print("done:", OUT, os.path.getsize(OUT) // 10**6, "MB")
