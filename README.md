# guessrAI-1

Open-weight model for image → coordinates — trained on a single 22GB 2080 Ti, beating closed-weight models like PIGEOTTO across every standard photo benchmark, with full weights and the 14.82M-location retrieval index released publicly.

<sub>*close behind Pinpoint on OSV-5M… stay tuned :)</sub>

**Weights & Index:** [huggingface.co/tennisb/guessrAI-1](https://huggingface.co/tennisb/guessrAI-1) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TennisBowling/guessrAI-1/blob/main/demo.ipynb)

---

## Benchmarks

![guessrAI-1 Benchmarks](assets/benchmarks.png)

All benchmarks are strictly leak-filtered (exact Flickr ID overlaps removed on IM2GPS3K/YFCC4K; 1 km spatial buffer on OSV-5M `04.zip`). Standalone gallery-free mode (Spherical Flow only) scores `3756` GS on OSV-5M, `3628` on IM2GPS3K, and `3175` on YFCC4K.

---

## Architecture

![guessrAI-1 Architecture](assets/architecture.png)

`~371M` trained parameters (`~1.41B` total including three frozen vision encoders):

- **Vision encoders (frozen):** `DINOv3-ViT-L/16`, `SigLIP2-SO400M`, and `StreetCLIP`.
- **Geo-projection ensemble (`3× 66M`):** Three complementary encoders mapping image features into a shared geographic embedding space.
- **Spherical flow (`2× 82M`):** S² Riemannian flow matching generating continuous `(lat, lon)` hypotheses directly on the globe.
- **Retrieval & reranking:** Multi-channel retrieval over a compact 14.82M-location FAISS index combined with spherical flow hypotheses, reranked by a GBDT + SetTransformer (`2.2M`) ensemble.

---

## Quickstart

```bash
pip install git+https://github.com/TennisBowling/guessrAI-1.git
```

### CLI

```bash
# Full retrieval mode (best accuracy — auto-downloads weights + compact 14.82M FAISS index)
guessrai predict photo.jpg --mode full --5crop

# Standalone mode (~600 MB weights, no gallery index, runs on 8–12 GB GPU)
guessrai predict photo.jpg --mode standalone
```

### Python API

```python
from guessrai import GuessRAI

model = GuessRAI.from_pretrained("tennisb/guessrAI-1", mode="full")
pred = model.predict("photo.jpg", five_crop=True)
print(pred["lat"], pred["lon"])
```
