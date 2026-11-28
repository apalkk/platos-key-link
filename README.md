# Plato's Key link

Code that passes a short message from one frozen language model to another as hidden states instead of text. The
sender reads the message; its hidden state at each message token is mapped into the receiver's hidden-state space by
one rotation and one scale and written over a placeholder position of the receiver's prompt, one rotated state per
message token. The receiver then answers a question about the message. The map is the "Plato's Key" map from the
Hazy Research blog post "Plato's Key" by Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré (25 November 2026):
https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key. This is an independent implementation, not the authors' code.

## The map

With Z_A, Z_B the two models' states at the same tokens and Z̃ = Z − μ: ẑ_B = μ_B + s·R(z_A − μ_A), where
R = UVᵀ from the SVD UΣVᵀ = Z̃_Bᵀ Z̃_A and s = ‖Z̃_B‖_F / ‖Z̃_A‖_F. One SVD per layer pair, no training. It is
fitted on WikiText-103, not on the test facts: 100,000 shared token positions for the Qwen pair, 85,612 word-final
token pairs for Llama with Qwen (their tokenizers differ).

## Run

```bash
pip install -r requirements.txt
python scripts/fit_map.py --config configs/link.yaml               # Qwen pair: fit maps for all layer pairs
python scripts/run_link.py --config configs/link.yaml --stage grid && python scripts/run_link.py --config configs/link.yaml --stage test
python scripts/run_link_crossfamily.py --config configs/link.yaml --stage all   # Llama-3.1-8B and Qwen2.5-7B
```

Models and WikiText-103 are downloaded from the Hugging Face Hub on first use (Llama-3.1-8B is gated). The `run_link`
scripts write one row per fact and condition to `results/*/raw/*.jsonl` and a `summary.json` (accuracies, intervals).

## What was measured

Each fact is one made-up sentence about a fictional person ("Linivan Bonkash was born in Istanbul."); without the
message the receiver almost never answers (0.0 to 0.2%, below). The receiver gets placeholders plus a question ("Linivan
Bonkash was born in the city of"); at one receiver layer each placeholder state is replaced by the rotated sender state
of the matching message token. An answer is correct if the text of its six greedy tokens, ignoring case and leading
whitespace, starts with the answer. Text = the message given as text; no message = the question alone. Controls: empty
placeholders, the receiver's mean state from the fit in every slot, the rotated states of another fact's message of the
same length (wrong message), a rotation fitted on mispaired positions (shuffled rotation), a random rotation, and random
states at the link states' distance from that mean; the last column is the best of these six and no message.

Accuracy (%) on 1,500 made-up test facts per direction (base models, float32). The layer pair (sender → receiver)
was chosen on 500 validation facts among layers 0, 2, …, 16 at 20% of each model's depth or deeper.

| Sender → receiver | Layers | Link | Text | No message | Best control |
|---|---|---|---|---|---|
| Qwen2.5-1.5B → Qwen2.5-7B | 6 → 8 | 99.3 | 99.7 | 0.0 | wrong message, 0.6 |
| Qwen2.5-7B → Qwen2.5-1.5B | 8 → 6 | 92.1 | 99.8 | 0.2 | wrong message, 1.7 |
| Llama-3.1-8B → Qwen2.5-7B | 16 → 8 | 97.1 | 99.7 | 0.0 | wrong message, 0.7 |
| Qwen2.5-7B → Llama-3.1-8B | 14 → 10 | 96.1 | 100.0 | 0.2 | random rotation and random states, 0.3 each |

`data/madeup/seed0/` holds these 2,000 facts (500 validation, 1,500 test, five relations); `scripts/make_madeup.py`
regenerates them with the word list `/usr/share/dict/words` (its sha256 is in `meta.json`).

## Hardware

One GPU holds both models of a pair in float32: 34.1 GiB of weights for the Qwen pair, 58.3 GiB for Llama-3.1-8B with
Qwen2.5-7B, plus activations; the reported runs used one GPU with 95 GiB of memory. The state caches take about 10 GB
(Qwen pair) and 26 GB (cross-family) of disk.

Licence: MIT for the code (see `LICENSE`); the models and WikiText-103 come under their own licences.
