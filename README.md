# FairVision — Age Group Classification Demo

A Streamlit demonstration of a CNN-based age group classifier built on the
FairFace dataset, with bias detection and mitigation applied.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project context

This demo was built as part of the IJSE **Certified AI & ML Engineer**
programme, individual assignment *FairVision: Detecting and Mitigating
Bias in a CNN-Based Age Group Classification System*.

The model is a custom CNN trained from scratch in PyTorch on a stratified
20,000-image subset of FairFace (0.25 configuration), with
**subgroup-balanced sampling** applied as a bias-mitigation strategy.

**Test-set metrics**
- Overall accuracy: ~42%
- Race accuracy gap: ~5 pp (reduced from ~11 pp baseline)

## Files

- `app.py` — Streamlit application
- `model.py` — CNN architecture definition
- `fairvision_model.pt` — trained PyTorch weights + metadata
- `requirements.txt` — pinned dependencies
- `sample_images/` — optional bundled sample face images

## Disclaimer

Research prototype. Not deployment-ready. Do not use for high-stakes
decisions.