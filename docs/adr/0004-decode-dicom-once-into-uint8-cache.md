# Decode DICOM once into a local uint8 Cache

JPEG 2000 / JPEG Lossless decoding is expensive and the Raw Data is on a latency-bound share, so decoding per epoch would leave four GPUs idle waiting on the network. The Preprocessing Pass decodes each Slice once, resizes (starting at 256×256), and stores uint8 arrays on `D:`; training and inference development read only the Cache.

**Considered options**: per-epoch decode with a large RAM cache (576 GB RAM could hold a lot, but it is lost on restart and still pays the first pass every session); float16 or full-resolution cache (does not fit `D:` at 820k Slices).

**Consequences**: resolution and windowing are fixed at preprocessing time; changing them means a new Preprocessing Pass (~2–4 h) and a new Cache, so cache versions are named by their parameters.
