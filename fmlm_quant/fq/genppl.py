"""Generative perplexity and entropy, ported from the official FMLM metrics.py.

Gen PPL: samples are decoded with the FMLM tokenizer (GPT-2 + [PAD]), re-tokenised with
the GPT-2 Large tokenizer (truncation/padding to 1024), scored by GPT-2 Large (FP32,
TF32 matmuls as in the official eval). Token-weighted over all samples. Tokens after the
first EOS are excluded except the first-EOS segment, exactly as the official code does.
Entropy: mean per-sample unigram entropy (nats) of the generated token ids.
"""
import math

import torch
import torch.nn.functional as F
import transformers


def fmlm_tokenizer(gpt2_dir):
    tok = transformers.AutoTokenizer.from_pretrained(gpt2_dir)
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": "[PAD]"})
    return tok


def sample_entropy(tokens):
    ents = []
    for sample in tokens:
        _, counts = torch.unique(sample, return_counts=True, sorted=False)
        p = counts.float() / counts.sum()
        ents.append(torch.special.entr(p).sum().item())
    return sum(ents) / len(ents)


class GenPPL:
    def __init__(self, gpt2_large_dir, device="cuda", batch_size=8):
        self.device = device
        self.batch_size = batch_size
        self.tok = transformers.AutoTokenizer.from_pretrained(gpt2_large_dir)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = transformers.AutoModelForCausalLM.from_pretrained(gpt2_large_dir).eval().to(device)

    @torch.no_grad()
    def __call__(self, texts, max_length=1024):
        enc = self.tok(texts, return_tensors="pt", return_token_type_ids=False,
                       return_attention_mask=True, truncation=True, padding=True,
                       max_length=max_length)
        samples = enc["input_ids"].to(self.device)
        attn = enc["attention_mask"].to(self.device)
        eos = self.tok.eos_token_id
        bs = min(self.batch_size, samples.shape[0])
        nll_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        tok_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        per_sample = []
        for i in range(samples.shape[0] // bs):
            s_all = samples[i * bs:(i + 1) * bs]
            a_all = attn[i * bs:(i + 1) * bs]
            for sc, ac in zip(torch.split(s_all, 1024, dim=-1), torch.split(a_all, 1024, dim=-1)):
                logits = self.model(sc, attention_mask=ac)[0].transpose(-1, -2)
                nlls = F.cross_entropy(logits[..., :-1], sc[..., 1:], reduction="none")
                first_eos = (sc == eos).cumsum(-1) == 1
                token_mask = sc != eos
                valid = first_eos[..., 1:] + token_mask[..., 1:]
                v = valid.to(torch.float64)
                nll_sum += (nlls.double() * v).sum()
                tok_sum += v.sum()
                per_sample.extend(((nlls.double() * v).sum(-1) / v.sum(-1).clamp(min=1)).tolist())
        ppl = math.exp((nll_sum / tok_sum).item())
        return ppl, per_sample
