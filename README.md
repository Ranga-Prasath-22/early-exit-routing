# Banking Intent Classification & Early-Exit Routing

Reproducible CPU replay, Lean 4 certificate proof, and prompt-reconstruction checks for two independent experiments on 600 held-out [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) messages scored with `Mistral-7B-Instruct-v0.2`.

Raw customer messages, model weights, and private research notes are excluded from this repository. Everything needed to refit the classifier, verify the review-queue gate, check the Lean 4 proof, and verify prompt hashes against a local Banking77 copy is included here.

## Quickstart

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python replay.py
python -m unittest discover -s tests -v
```

`replay.py` verifies SHA-256 checksums for `data/classifier.npz` and `data/review.npz`, refits the layer-20 ridge classifier from scratch without using ground-truth labels, replays both NVIDIA T4 third-view review runs, and checks every metric against `data/expected.json`.

## Experiment 1: Label-Free Layer-20 Classifier & Error Detection

Each of the 600 Banking77 messages is formatted as a three-choice intent classification prompt across five disjoint intent triplets (120 messages per fold, 15 unseen intents total).

- **Training without human labels:** Using five-fold cross-validation over held-out intent groups, a ridge classifier on Mistral-7B's layer-20 hidden state (`p0_h20`, `p1_h20`) is fit to the model's own averaged logits across two cyclic answer orders (`A, B, C` and `B, C, A`). Ground-truth labels are never passed to `distill()`.
- **Confidence-based recheck:** The least confident 25% of messages (`150/600`) are rechecked using the reordered view and averaged with the first prediction.

| Method | Correct / 600 | Accuracy |
| --- | ---: | ---: |
| Raw Mistral-7B (single layout) | 446 | 74.33% |
| Layer-20 classifier (single layout, no labels) | 491 | 81.83% |
| Layer-20 + 25% confidence recheck (`cascade`) | **512** | **85.33%** |

- **Error-detection AUROC** (ranking Mistral-7B errors using the classifier's confidence): **`0.617` -> `0.924`**.

### Fold-by-fold breakdown

Gains are positive on every held-out intent group, though uneven across groups — Fold 3 alone accounts for 32 of the 66 extra correct predictions:

| Fold (3 held-out intents, 120 msgs) | Raw Mistral-7B | Layer-20 + 25% Recheck | Delta |
| --- | ---: | ---: | ---: |
| Fold 0 | 88 | 89 | +1 |
| Fold 1 | 85 | 97 | +12 |
| Fold 2 | 113 | 119 | +6 |
| Fold 3 | 82 | 114 | +32 |
| Fold 4 | 78 | 93 | +15 |
| **Total** | **446** | **512** | **+66** |

## Experiment 2: Certified Third-View Early Exit for Review Queues

In a separate experiment on the same 600 messages (24 human-review slots per 120-message group, 120 review slots total), a three-view ensemble selects both a label per message and the top-24 least-confident messages per group for review.

After observing the first two cyclic layouts:
1. Any message whose top class cannot be overtaken by the unobserved third view (`lead > 1`) has a fixed winner.
2. All remaining undecided messages (`217`) are queried on the third view first, establishing a conservative review-queue cutoff per group.
3. Only fixed-winner messages whose worst-case third-view risk can still reach that cutoff (`151`) are queried; the remaining **`232/600` (`38.7%`)** final-stage calls are skipped.

| T4 Run | Undecided queried | Cutoff checks | Final calls skipped | Label flips vs. dense | Queue replacements vs. dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| Run 1 | 217 | 151 | **232 / 600 (38.7%)** | **0** | **0** |
| Run 2 | 217 | 151 | **232 / 600 (38.7%)** | **0** | **0** |

`tests/test_replay.py` additionally stress-tests the 232 omitted rows against extreme vertex and random probability-simplex completions to verify that no valid third-view probability vector can alter any predicted label or review-queue membership.

## Formal Verification (Lean 4)

`proof/Gate.lean` formalizes the local winner-stability and cutoff-outranking inequalities (`stableWinner`, `belowCutoff`, `outranked`) using Lean 4 (`leanprover/lean4:v4.30.0`, no custom axioms):

```bash
lean proof/Gate.lean
```

## Rebuilding Prompts & Features From Banking77

To verify that the saved features correspond to the exact Banking77 test prompts without redistributing the dataset, download `categories.json` and `test.csv` from [PolyAI's Banking77 repository](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) into a local folder and run:

```bash
python tools/extract.py /path/to/banking_data
```

This reconstructs all 1,200 prompts (600 messages x 2 layouts), checks every row ID and label against `data/classifier.npz`, and verifies the SHA-256 prompt digest (`85db2b97...`). Passing `--output new_features.npz` on a CUDA GPU re-extracts the `Mistral-7B-Instruct-v0.2` layer-20 features and logits from scratch.

## Repository Layout

- `replay.py` — CPU reproduction of both experiments and checksum verification
- `data/` — Saved numeric tensors (`classifier.npz`, `review.npz`), SHA-256 manifest, and expected metrics (no raw text)
- `proof/Gate.lean` — Lean 4 proof of the early-exit winner and queue-cutoff inequalities
- `tools/extract.py` — Prompt reconstruction, SHA-256 check, and optional CUDA feature extraction
- `tests/test_replay.py` — Unit and adversarial-completion tests

## Scope & Limitations

- Experiment 1 (layer-20 classifier + 25% recheck) and Experiment 2 (three-view review-queue gate) are **two separate experiments** run on the same 600 held-out Banking77 messages; their savings do not stack directly.
- Experiment 1's 25% recheck threshold is selected at the batch level (`150/600` lowest-confidence predictions) without consulting ground-truth labels.
- Experiment 2's exact-preservation guarantee holds for fixed probability vectors; GPU batch-composition changes can introduce floating-point differences in practice, which is why two separate compact vs. dense T4 traces are checked directly.
- All tasks are constrained next-token probes (`A`/`B`/`C`) on a public benchmark; no live payments or production support actions were evaluated.

## License

MIT License — see `LICENSE`.
