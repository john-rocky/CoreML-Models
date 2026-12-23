# Nitro-E conversion notes

The upstream code is vendored in `core/`. The text encoder is `meta-llama/Llama-3.2-1B`, a gated model on Hugging Face: request access there before the end-to-end run.

- `test_transformer_only.py`: E-MMDiT, 302.4M params; the weights load (missing=0, unexpected=0), dummy forward 0.15 s/step (CPU, FP32).
- `test_vae_only.py`: DC-AE decoder, 159M params, 6.3 s per decode, scaling_factor=0.41407.
- `run_pytorch_reference.py`: end-to-end reference run (needs the Llama weights). FP32 on CPU is the safest; MPS with bf16 is flaky for the DiT.

```bash
cd conversion_scripts/Nitro-E
python3 run_pytorch_reference.py --device cpu --out reference_out.png
```

## Known conversion risks
- `einops.rearrange` with ASA pattern `'b (l s n) c -> (b s) (l n) c'` — must rewrite with reshape+permute for CoreML tracing.
- `JointAttnProcessor2_0` uses SDPA → may need `qk_norm='rms_norm'` hand-rewrite.
- Llama 3.2 1B FP16 is ~2.5GB; need INT4 block-wise quantization to fit iPhone budget (target ~0.62GB).
- FlowMatchEulerDiscreteScheduler must be ported to Swift (simple: sigma = t / num_train_timesteps, x_{t-1} = x_t + (sigma_{t-1} - sigma_t) * v_pred).

## Files modified vs upstream
- `core/tools/inference_pipe.py`: whitespace fix (tab→spaces in else branch).
- `core/models/emmdit_pipeline.py`: removed two `device = torch.device('cuda')` hardcodings → `self._execution_device`.
