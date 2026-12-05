# Lessons

1. **Judge decoded-file parity against the reference fed the same decoder's bytes.**
   - Failure mode: end-to-end image cosine to the reference was 0.95–0.99 although network (fp32 1.0000000)
     and preprocessing (≤ 1e-6) parity were exact. It looked like a port bug.
   - Detection signal: the same pipeline on PIL's bytes gave 0.9996; ImageIO vs PIL pixels differ by mean
     0.3–0.4, max 17–37 levels (chroma upsampling); σ = 0.5-level noise alone moves the *reference* to 0.996.
   - Prevention rule: dump the Swift decoder's bytes, run the reference on them; if the reference moves by the
     same amount, gate on the task metric (retrieval/classification agreement), not cosine.
2. **`ProcessInfo.processInfo.environment` in a hot path skews benchmarks.**
   - Failure mode: an env-var toggle inside RMSNorm/RoPE made the baseline ~10% slower.
   - Prevention rule: read experiment toggles once (static), or use separate builds.

## zsh doesn't word-split unquoted variables
- Failure: `I=$(ls … | head -12); clipstral classify $I` passed all 12 paths as one argument; the CLI
  reported "Could not decode image_11.jpg" (lastPathComponent of the joined string), which looked
  like a decoder or quantization bug.
- Signal: the failing name is always the last file in the list, and the same file decodes alone.
- Rule: in this shell use arrays (`I=(dir/*.jpg)`) or `${=I}`. Reproduce with one file before
  suspecting the library.
