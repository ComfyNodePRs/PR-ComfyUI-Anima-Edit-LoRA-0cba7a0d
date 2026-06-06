# ComfyUI Anima Edit ReferenceLatent

Compatibility node for Anima Edit LoRAs in ComfyUI.

ComfyUI's built-in `ReferenceLatent` workflow passes one or more reference
latents through the standard `reference_latents` condition. Anima Edit LoRAs
expect those references to be concatenated onto the DiT latent time axis:

```text
target latent + ref1 latent [+ ref2 latent ...] -> predict target
```

This node adds that model patch without replacing your LoRA loader.

## Node

- Internal key: `WochenlongAnimaEditReferenceLatentPatch`
- Display name: `Anima Edit ReferenceLatent Patch`
- Category: `anima/edit/reference`

The `Wochenlong` prefix is intentional so this node does not collide with
other Anima, Edit, or ReferenceLatent custom nodes.

## Usage

1. Clone this repository into `ComfyUI/custom_nodes/`.
2. Restart ComfyUI.
3. Load an Anima model with the normal ComfyUI loaders.
4. Apply your trained Anima Edit LoRA with a compatible loader.
5. Add `Anima Edit ReferenceLatent Patch`.
6. Use ComfyUI's built-in `ReferenceLatent` node to attach one or more
   reference latents to the sampler workflow.
7. Send the patched model to `KSampler`.

The node supports both single-reference and multi-reference workflows. Each
reference latent must match the target latent channel count and spatial size.
Batch size `1` references are expanded to the sampler batch, which covers
normal CFG batching.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/wochenlong/ComfyUI-Anima-Edit-ReferenceLatent.git
```

## Test

```bash
python -m pytest tests -q
```
