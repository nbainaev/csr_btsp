# Current observation access

`timing.py` imports the preceding immutable `../sol` harness. It uses its data, fitted lookup, learner, optimizer, score and evaluation file functions without editing the archived files. `timing_kernel.cpp` differs from the original acting kernel only in the size and contents of the returned head input and the actor's first-layer dot product. The predictor consumes the same 78-value token after the action, with unchanged recurrent dynamics, transitions, reward and sampling loop. Both actor and critic retain 128 hidden units. The first-layer weight arrays have 138 columns. The original weights and biases are drawn byte-identically and only the ten new columns start at zero. The delayed suffix is identically zero, while the current suffix holds the pre-action observation indicator. The actor computes the old hidden dot product and adds the one indicated cue weight only in the current condition. Both arms use the archived optimizer and critic forward path with the corresponding saved 138-value state.

From this directory, on the authorized host, use a unique output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B timing.py fixture --out /path/to/fixture --workers 1 --sol-source ../sol
```

Following independent fixture and source review:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -B timing.py production --out /path/to/production --workers 10 \
  --sol-source ../sol --confirm-production CSR-TIMING-20270101-v1
```

Each root has eight arms `<encoding>__<condition>` for the four previously selected encodings and `delayed` and `current` conditions. Fixture roots exercise all arms at checkpoints 4 and 29. Production uses 32 independent roots, 256 fits, and the five existing checkpoints. The original compiler flags and NumPy/stdlib dependencies are retained. The wrapper builds the original libraries and a separate timing library, recording the latter's command and source/binary hash in `kernels/timing_build.json`.

The `data.json`, `data.npz`, per-arm `result.json` and `evaluation.npz` receipt schemas are inherited. `timing_checks.json` per arm records exact suffix verification across all acting calls, numbers of episodes and steps, observed maximum cue-column gradient and weight magnitude for each head, and fixture-only maximum hidden recurrence and policy logit errors. The observation wrapper calls the same archived Adam routine with identical arguments in both arms. It requires zero gradients and unchanged zero cue weights in delayed heads. The fixture additionally requires nonzero current cue gradients and weights in both heads after actual updates. Production records gradient and weight magnitudes without selecting on them. The real fixture recomputes every saved pre-action recurrence locally, checks the cue against the actual transition trajectory, and checks BLAS-based actor logits on every nonuniform action. On a separate initial evaluation episode, the fixture compares both augmented arms with the original 128-dimensional acting kernel, including actions, recurrent states, predictions, rewards, policy logits and critic values. A synthetic head with one nonzero cue weight checks sensitivity of both actor and critic to the current observation. The paired arms' warm-up checkpoint hashes, scores, evaluation and probe tapes, and warm-up training metrics must agree exactly before a root is marked complete.

`finished.json` records root-level configuration and receipt hashes, archived and augmented initial head hashes, shared initialization, and fixture equivalence checks. The run manifest records both new source hashes, the frozen protocol hash, the verified original source manifest, the complete root/arm list, and exact selections and invocation. A final receipt requires all roots and arms and revalidates source identities. Statistical summaries and independent trip/tape reconstruction are external to this wrapper.
