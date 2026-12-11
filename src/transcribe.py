import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def transcribe(ds, model_dir: str, batch_size: int = 16) -> list[str]:
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    proc = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir).to(dev).eval()
    out = []
    for i in range(0, len(ds), batch_size):
        b = ds[i:i + batch_size]
        inputs = proc([a["array"] for a in b["audio"]], sampling_rate=16_000,
                      return_attention_mask=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            ids = model.generate(**inputs, language="en", task="transcribe", max_new_tokens=225)
        out += proc.batch_decode(ids, skip_special_tokens=True)
    return out
