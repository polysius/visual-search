# visual-search

Visual search over product images with fine-tuned embeddings. A query photo is embedded, matched against a FAISS index of gallery images, and the closest products are returned.

Pipeline:

```
query image -> [optional YOLO crop] -> vision encoder (CLIP, LoRA fine-tuned, as ONNX) -> L2 normalise -> FAISS flat index -> ranked gallery
```

The YOLO crop is off by default because it did not help on SOP, and the API does not use it. The encoder can be CLIP or DINOv2 small. CLIP is more accurate and is the one used in the examples below. DINOv2 small is a quarter of the size and keeps most of the accuracy, see `RESULTS.md`.

## Results at a glance

- LoRA fine-tuned CLIP raised recall@1 from 0.604 to 0.831 on the Stanford Online Products test split (one seed).
- DINOv2 small reaches recall@1 0.809 with a quarter of the parameters.
- Training took about 17 minutes on an RTX 3060. The API answers in 50 to 70 ms per request on CPU.
- A YOLO crop before embedding did not help, so it is off by default.

Details and caveats are in RESULTS.md.

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M1 | Baseline retrieval: pretrained embeddings, FAISS, recall@1/5/10 and mAP | Done. Baseline numbers for CLIP and DINOv2 small are in `RESULTS.md` |
| M2 | LoRA contrastive fine-tuning | Done for CLIP: recall@1 0.604 to 0.831 on the SOP test split, see `RESULTS.md`. DINOv2 is covered in M5 |
| M3 | YOLO crop before embedding | Built and measured. No crop setting beat full images on recall@1 or mAP on SOP validation, so it is off by default, see `RESULTS.md` |
| M4 | ONNX export, FastAPI upload endpoint, latency table | Done. About 50 to 70 ms per request for a typical photo on CPU, see `RESULTS.md` |
| M5 | Fine-tune and serve DINOv2 | Done. DINOv2 small reaches recall@1 0.809 on the SOP test split against CLIP's 0.831, with a quarter of the parameters, see `RESULTS.md` |

## Dataset

The spec default, DeepFashion In-Shop, is released under a signed agreement and cannot be fetched by a script. This project uses Stanford Online Products (SOP), also one of the spec options. Both loaders exist in `src/visual_search/datasets.py`, so In-Shop can be used once access is granted.

SOP protocol: the test split is both query set and gallery. Each query is ranked against every other test image, and the query itself is removed from its own ranking.

## Metrics

`src/visual_search/metrics.py` holds the metrics, using numpy only.

* recall@k is a hit rate: the share of queries with at least one correct match in the top k.
* mAP averages precision over every correct match in the full ranked gallery.

Both are checked against hand-computed cases in `tests/test_metrics.py`.

## Run

```
pip install -e .[dev]
DATA_DIR=~/vs-data scripts/download_sop.sh
python -m visual_search.run_baseline --dataset sop --data-dir ~/vs-data \
    --model openai/clip-vit-base-patch32 --out artifacts/m1_clip.json
pytest
```

`--limit N` embeds only the first N images, for a quick smoke run.

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check` and `pytest` on every push to `main` and every pull request. The tests run on Python 3.10 and 3.13 with the CPU build of torch, and they need no model downloads or GPU. To run the same checks locally, install with `pip install -e .[dev,serve]` and run `ruff check src tests scripts`, `ruff format --check src tests scripts` and `pytest`.

Fine-tune with LoRA, then score the best epoch on the test split:

```
python -m visual_search.train --data-dir ~/vs-data --device cuda --out-dir artifacts/m2_clip
python -m visual_search.run_baseline --dataset sop --data-dir ~/vs-data --device cuda \
    --adapter artifacts/m2_clip/best --out artifacts/m2_clip_test.json
```

Crop each image to its detected object before embedding. This needs the `detect` extra (`pip install -e .[detect]`). The detector saves its boxes once, and `run_baseline` reads them:

```
python -m visual_search.detect --data-dir ~/vs-data --split validation --out artifacts/boxes_val.json
python -m visual_search.run_baseline --dataset sop-val --data-dir ~/vs-data --device cuda \
    --crop artifacts/boxes_val.json --crop-strategy top
```

`scripts/sweep_crop.ps1` compares several crop settings on the validation classes. Cropping is off unless `--crop` is given, and it works with the SOP datasets only.

Export the fine-tuned model to ONNX, build a gallery index, and serve it. This needs the `serve` extra (`pip install -e .[serve]`):

```
python -m visual_search.export --adapter artifacts/m2_clip/best --out artifacts/onnx/clip_lora.onnx
python -m visual_search.build_index --data-dir ~/vs-data --split test --device cuda \
    --adapter artifacts/m2_clip/best --out-dir artifacts/gallery_test
python -m visual_search.serve --onnx artifacts/onnx/clip_lora.onnx --gallery-dir artifacts/gallery_test
curl -F file=@photo.jpg "http://127.0.0.1:8000/search?k=5"
```

To use DINOv2 small instead, pass `--model facebook/dinov2-small` to `train`, `export` and `build_index`, give each its own output path, and start the server with the matching `--onnx` and `--gallery-dir`. The server will not load a gallery built for another model.

`run_baseline --onnx artifacts/onnx/clip_lora.onnx` scores the ONNX model with the same metrics, on the CPU. `scripts/benchmark_latency.py` produces the latency table (add `--skip-torch` on a machine short of memory), and `scripts/smoke_check_server.py` queries a running server and checks its upload limits. Both scripts need the `dev` extra (`pip install -e .[dev]`), and the benchmark also needs a CUDA build of torch unless you pass `--skip-torch`. The server refuses uploads over 10 MB, images over 64 million pixels and images more than 100 times longer than wide, and it will not load a gallery that was embedded with different fine-tuned weights than the ONNX model. The server binds to 127.0.0.1 and does no authentication or rate limiting. A query that is itself a gallery image matches itself at rank 1, which says nothing about retrieval quality. The ONNX files are 352 MB for CLIP and 87 MB for DINOv2 small, and stay out of git, like every file under `artifacts/`.

Training holds out 1,000 whole classes of the SOP train split for validation and writes `best`, `last` and `log.json` to the output folder. The test split is only used by the second command.

The model wrapper uses Hugging Face transformers rather than open_clip. Its attention projections are plain linear layers, which LoRA and ONNX export both support, and the baseline, fine-tuned and exported models share one code path.

M2 trained locally on a 6 GB RTX 3060 in about 17 minutes, so Kaggle is not needed for CLIP.
