# Run the tiny-SD UNet on the AIE with aiegraph and generate an orange

This tutorial walks you step by step through deploying the UNet of **bk-sdm-tiny** (a small 256×256 Stable Diffusion model) to a first-generation VEK385 board (palmyra, A78 APU + AIE2PS): the A78 runs the C code TVM generates, and conv, Linear and attention run on the AIE. Then the text encoder and the VAE run on the host while every UNet step runs on the board, and together they generate a picture of an orange.

Every command was run on palmyra213 (10.23.224.213); the results are in [Measured results](#measured-results) at the end.

![The orange generated on the board](tiny-sdm-unet-orange.png)

---

## 0. How it works

```
                    ┌────────────────────── build_unet.py (x86, once, about 26 minutes) ──────────────────────┐
 unet_sim.onnx ──► aiegraph.load ──► aiegraph.convert(target="a78") ──► TVM C: graph_driver.c (calls each layer on the A78)
                                         │
              partition_p4a.json ──► 156 layers go to the AIE: 48 conv + 72 Linear + 36 attention
                                         │
                  unet_aie.py / fa_attn.py: generate aiehlc kernels per layer shape (gemm_kacc_*, flash-attention)
                                         + host functions unet_aie_conv / linear / attn (pack → kernel<<<mesh>>> → scatter)
                                         │ rewrite graph_driver.c: these 156 call sites now call the host functions
                                         ▼
                  aiegraph build ──► main.elf (650 MB: A78 code + AIE kernels + bf16 weights + .aiehlc_io input section)
                    └──────────────────────────────────────────────────────────────────────────────────────┘

 Image generation (run_orange.sh):
   prompt ─► CLIP text encoder (host) ─► 25 steps × 2 (CFG) = 50 UNet calls ─► VAE decode (host) ─► PNG
                                          │ each call:
                                          │   aiehlc_elfio.py patch  writes this call's inputs into the ELF's .aiehlc_io section
                                          │   apppaltest.py --netload sends the ELF to the board and runs the UNet once
                                          │   reads the result back from the board's output dump and compares cos with onnxruntime on the host
```

Key points:

- **The A78 runs the whole network's C code.** `aiegraph.convert` compiles the ONNX into C with TVM, `arm_build.py` flattens it into one `graph_driver.c` that calls the layers in order. The A78 on the board is bare-metal and needs no Linux or python.
- **AIE kernels are written in the aiehlc programming model.** Each kernel is a `__global__` function that uses `aie::program_id()`, `aie::load_buffer()`, `aie::store_buffer()` to describe which block each core reads and writes; DMA, routing and locks are derived by aiehlc. The host takes 4×4 = 16 cores with `device.partition(...)` and launches with `kernel<<<mesh>>>(...)`.
- **One launch per layer.** A conv first does im2col on the A78 to become a matrix multiply, then goes to `gemm_kacc`: K is accumulated inside the core, and the whole layer is launched once. Attention's QKᵀ, softmax and ×V are fused into one flash-attention kernel.
- **Runtime input.** The input sits in a dedicated `.aiehlc_io` section of the ELF; changing the input needs no rebuild, only this section changes.
- **Launch acceleration.** Enabled: warm launch (the kernel is loaded only once), the 5 control-packet AOT pragmas, and KCO (`#pragma KERNELCONFIGOFFLOAD`, the core configures its own DMA).

---

## 1. Prerequisites

**Hardware**
- a palmyra board with the "receive while placing" netboot supervisor installed, e.g. palmyra213 (10.23.224.213). The whole-network ELF is 650 MB; the old supervisor's 94 MiB staging cannot hold it.
- This machine can reach the board through `script/test/apppaltest.py --netload`.

**Software**

| What | Path used in this tutorial | Notes |
|---|---|---|
| aiehlc source, `unet_tutorial` branch | `aiehlchj` repository | all code of this tutorial is on this branch |
| LLVM/MLIR build | `/scratch/staff/huaj/llvm-project/build` | to build aiehlc |
| Vitis 2026.x and the aarch64 bare-metal toolchain | found by `script/setup.sh` | same as for any aiehlc use |
| Python environment (numpy, onnx, onnxruntime, Pillow, and aiegraph's dependencies) | `/scratch/staff/huaj/aiehlc/.venv/bin/python3` | used for building and for image generation |
| bk-sdm-tiny ONNX | `/scratch/staff/huaj/modelzoo/artifacts/bk-sdm-tiny/` (`unet_sim.onnx`, `unet.onnx`, `pipeline_ref_256/p00_steps.npz`, `p1/parts/`) | for the build |
| bk-sdm-tiny model zoo | `/scratch/staff/huaj/aiehlc/model_zoo/bk-sdm-tiny/` (text encoder, UNet, VAE, tokenizer) | for image generation |
| `aie_imagegen` (with `palmyra_stage_runner`) | `/scratch/staff/huaj/aiehlc/aiehlc-sdxl-wt/palmyra-runner/script` | aiehlc-sdxl repository, branch `jane/palmyra-stage-runner`, at least 7245e1f (includes the read-back fix) |

Two variables are used below:

```bash
export AIEHLC=/scratch/staff/huaj/aiehlc/aiehlcopensource/aiehlchj   # repository root
export WORK=$HOME/unet_work                                          # your work directory (inputs, build output, images)
export PY=/scratch/staff/huaj/aiehlc/.venv/bin/python3
mkdir -p $WORK
```

---

## 2. Get the code

Check out the `unet_tutorial` branch with a worktree:

```bash
cd $AIEHLC
git worktree add .worktrees/unet_tutorial unet_tutorial
export T=$AIEHLC/.worktrees/unet_tutorial
```

A worktree has no BSP workspace and no private alib; link them from a tree that already has them (skip this step in a full clone):

```bash
bash $T/script/worktree.sh link-deps $T --from $AIEHLC/.worktrees/unet_m2_int6 --private-alib
ls -d $T/thirdparty/arch/*/workspace      # the workspace should be listed
```

All files used by this tutorial are under `$T/example/aiegraph/unet_bk_sdm_tiny/`:

| File | Purpose |
|---|---|
| `build_unet.py` | build entry: ONNX → aiegraph → TVM C + AIE kernels → `main.elf` |
| `unet_aie.py` | generates the `gemm_kacc_{ch}x{k}x{px}` kernels and host functions, rewrites `graph_driver.c` |
| `fa_attn.py` | generates the flash-attention kernel |
| (aiegraph `keep_layout_codegen`) | keeps the layout between layers, removing the layout transforms on the A78 (`emod.keep_layout()`) |
| `partition_p4a.json` | which layers go on the AIE |
| `a78_layer_cflags.txt` | compile options for the TVM C code on the A78 (NEON) |
| `export_real_io.py` | exports one real UNet input and the x86 reference output |
| `run_orange.sh` | produce the image: the host runs the text encoder and the VAE, the board runs the UNet |

---

## 3. Build aiehlc

```bash
cmake -S $T -B $T/build \
      -DLLVM_DIR=/scratch/staff/huaj/llvm-project/build/lib/cmake/llvm \
      -DMLIR_DIR=/scratch/staff/huaj/llvm-project/build/lib/cmake/mlir
cmake --build $T/build --target aiehlc -j 32          # about 1 minute
ls -la $T/build/aiehlc
```

Always use the aiehlc built from this branch. It carries two KCO fixes; with another aiehlc, enabling KCO fails to link or hangs on the board:
- the `kernel_tm.h` link fix (d5ee489);
- the fix for the KCO configuration plan not being reset per kernel in multi-kernel programs (6776083).

---

## 4. Export one real input

The build needs one real input, both as the initial contents of the `.aiehlc_io` section and for the self-check on the board:

```bash
/scratch/staff/huaj/modelzoo/venv/bin/python -I $T/example/aiegraph/unet_bk_sdm_tiny/export_real_io.py \
    --step 0 --branch cond --out $WORK/real_io
```

The last line should be:

```
REAL_IO OK parts=25 data=p00/step0/cond batch_idx=1 t=999 sample_crc32=150c323f unet_in_crc32=a5b911e2 ... sim_vs_full cos=1.0000000
```

`unet_in_crc32=a5b911e2` is the fingerprint of this input; the board prints it later so you can check it.

---

## 5. Build the UNet ELF

```bash
cd $T/example/aiegraph/unet_bk_sdm_tiny
env -u AIEHLC_ROOT AIEHLC_BIN=$T/build/aiehlc $PY build_unet.py \
    --onnx /scratch/staff/huaj/modelzoo/artifacts/bk-sdm-tiny/unet_sim.onnx \
    --real-io $WORK/real_io \
    --wdtype bf16 \
    --partition partition_p4a.json \
    --aie conv,linear,attn --attn-fa --keep-layout --kincore \
    --launch-opt warm --ctrlpkt aot-kco \
    --arm-layer-cflags-file a78_layer_cflags.txt \
    --runtime-io --dump-out \
    --out $WORK/build 2>&1 | tee $WORK/build.log
```

What each switch does:

| Switch | Effect |
|---|---|
| `--wdtype bf16` | store the weights as bf16 (0.65 GB); bf16 multiplies and fp32 accumulation on the AIE |
| `--partition partition_p4a.json` | which layers go to the AIE |
| `--aie conv,linear,attn` | put the conv, Linear and attention classes on the AIE |
| `--attn-fa` | attention's QKᵀ, softmax and ×V fused into one flash-attention kernel |
| `--keep-layout` | AIE outputs are written directly in the layout the next layer needs, removing 56 layout transforms on the A78 |
| `--kincore` | one launch per layer, K accumulated inside the core (without this switch it falls back to one launch per 64³ block) |
| `--launch-opt warm` | load the kernel once, then launch it repeatedly |
| `--ctrlpkt aot-kco` | the 5 control-packet AOT pragmas, plus KCO |
| `--arm-layer-cflags-file` | NEON compiler flags for the TVM C code on the A78 |
| `--runtime-io --dump-out` | put the inputs in the `.aiehlc_io` section and dump the output to the console; needed for image generation |

`partition_p4a.json` is in this directory (committed with the code); build.sh / smoke test / orange all use it.

### 5.1 build_unet.py only has "declare groups + generate templates"

All offloads are done by aiegraph; `build_unet.py` no longer rewrites any C code (no `patch_driver`, and no replacing
`generate_driver`, `emod.offload` does not need `force=True`). It does only these things to aiegraph:

| Step | aiegraph call | What it does |
|---|---|---|
| Match | `emod.match("conv"/"linear", partition=...)`, the attention matcher | maps each partition row to TVM calls, giving the groups (inputs, outputs, weights) |
| Declare groups | `emod.offload_group(g, kcc, steps=[ag.step(...)])` | conv / linear are one call per group; flash-attention is a multi-call group (pack Q/K/V + run O, calls such as softmax are deleted by aiegraph). Placement, deletion and early-write checks are done on graph.json, results recorded in `layers/partition.json` |
| Weights | `weights=g.w.as_bf16(layout=...)` | the weights sit in weights.bin directly in the bf16 layout the kernel wants, read in place |
| Driver template | `emod.driver_template(**unet_aie.driver_template(att))` | FA kernel declarations, PROF timing macros, `graph_bf16_expand` timing; aiegraph puts them at fixed anchors (anchors must be unique; applying twice is an error) |
| keep-layout | `emod.keep_layout(plan)` | AIE outputs are written directly in the next layer's layout |
| Check + build | `emod.offload(..., check="group")`, `emod.build(target="a78")` | group-level x86 check (TVM C chain vs steps, cos≥0.999), one library, one `routing()` |

About 26 minutes. The log should show:

```
[build_unet] KINCORE layers=156 launches_planned=258 kernel=bf16_gemm_kacc; shapes=38
[build_unet] ctrlpkt=aot pragmas=6
[build_unet] graph_driver.c: 156 partition call sites -> unet_aie_conv (48) + unet_aie_linear (72) + unet_aie_attn (36) (aiegraph group steps + driver template)
[build_unet] AIO section ... bytes=253248 n_in=3 crc32=a5b911e2 dump_out=1
[build_unet] built .../main.elf -> $WORK/build/main.elf (657,579,872 B; weights.bin 646,757,376 B)
GATE_RC=0
```

To look at what was generated:
- the rewritten graph driver: `$WORK/build/ag_work/arm_build/graph_driver.c` (look for `unet_aie_conv(`);
- all AIE kernels and host functions: `$WORK/build/aiek_src/aiek_unetconv.cc`.

---

## 6. Run the UNet once on the board (smoke test)

First run once with the input built into the ELF, to confirm the ELF is correct on the board:

```bash
cd $T
$PY script/test/apppaltest.py -board palmyra -host 10.23.224.213 -y --netload \
    --netload-wait 1800 --netload-reply-timeout 600 --netload-max-run-ms 300000 \
    $WORK/build/main.elf 2>&1 | tee $WORK/smoke.log | \
    grep -E "^Host: |\[netboot\] run|in_crc32_board|^unet: graph_run|^LAUNCH warm|^CMP unet"
```

You should see (about 35 seconds):

```
[devlock] acquired 10.23.224.213 (...)
Host: huaj@10.23.224.213
[netboot] run 711: placed 655298632 bytes, ... stream=1 elf_size=657579872
INPUT unet sample+timestep_i32+ehs in_crc32_board=a5b911e2 expect=a5b911e2 MATCH (timestep=999) runtime_io=1
unet: graph_run 1295.470 ms, output elems=4096 (ref 4096)
LAUNCH warm ms_per_launch=2.937 launches=258 aie_wall_ms=757.633 ... ctrlpkt=aot aot_fallbacks=0
CMP unet board=palmyra213 data=p00/step0/cond in_crc32=a5b911e2 cos=1.000000 maxabs=0.00324592 dtype=bf16 aie_launches=258 coreen_calls=258 run_rc=0 aie_flop_frac=1.000 PASS
```

How to read these lines:
- `in_crc32_board=… MATCH`: the input the board read is exactly the one you gave;
- `aie_launches=258 coreen_calls=258`: the AIE really was launched 258 times and did not silently fall back to the A78;
- `cos=1.000000 … PASS`: matches the onnxruntime result on x86;
- `graph_run 1295.470 ms`: the time of one UNet call.

**Note:** `apppaltest.py` returns 0 even when the board prints FAIL, so always check the `CMP … PASS` line, not just the return code.

---

## 7. Generate the orange

```bash
cd $T/example/aiegraph/unet_bk_sdm_tiny
./run_orange.sh $WORK/build/main.elf $WORK/img 2 25      # seed 2, 25 steps: all 50 UNet calls on the board
```

`run_orange.sh` does three things:
1. Create a private model zoo in `$WORK/img/zoo/bk-sdm-tiny/` linking to the bk-sdm-tiny ONNX files, then write an `aie/aie_manifest.json` that hands the UNet step to the board runner. The runner's command line is roughly:

   ```
   python -m aie_imagegen.palmyra_stage_runner {in} {out} \
       --elf $WORK/build/main.elf --elfio $T/src/tool/elfio/aiehlc_elfio.py --launcher $T \
       --host 10.23.224.213 --calls-dir ... --steps-log ... \
       --map timestep=timestep_i32:int32 --map encoder_hidden_states=ehs --out-shape 1,4,32,32 \
       --ref-onnx .../bk-sdm-tiny/unet.onnx
   ```

   The two `--map`s map the input names `aie_imagegen` provides (`timestep` is int64, `encoder_hidden_states`) to the input slots in the ELF (`timestep_i32`, `ehs`).
2. Run `aie_imagegen --backend aie`: the text encoder and the VAE run on the host; for each UNet call the runner writes this call's inputs into a copy of the ELF, netloads it to the board, runs it, and reads the result back. There is no host fallback: if any board call fails, the image fails.
3. Summary: each call writes one `STEP …` line to `$WORK/img/steps_s2.log` with the input crc the board read, `graph_run_ms`, and the cos against onnxruntime.

Parameters: prompt "a photo of an orange, citrus fruit, high quality", negative prompt "blurry, deformed, low quality", 256×256, guidance 7.5. Override them with the environment variables `PROMPT`, `NEG`, `GUIDANCE` and `BOARD`.

**Compare with the host version (optional).** First generate a reference image on the host with the same parameters:

```bash
cd $WORK && PYTHONPATH=/scratch/staff/huaj/aiehlc/aiehlc-sdxl-wt/palmyra-runner/script $PY -m aie_imagegen \
    -p "a photo of an orange, citrus fruit, high quality" --negative-prompt "blurry, deformed, low quality" \
    -o $WORK/host_seed2.png --backend host --zoo /scratch/staff/huaj/aiehlc/model_zoo \
    --model bk-sdm-tiny --size 256 --steps 25 --seed 2 --guidance 7.5 --decoder vae
```

Then let `run_orange.sh` also compute PSNR and cos:

```bash
REF=$WORK/host_seed2.png ./run_orange.sh $WORK/build/main.elf $WORK/img 2 25
```

---

## Measured results

Measured on palmyra213 on 2026-11-16, seed 2, 25 steps:

```
[run_orange] UNet calls on the board: 50, cos_OK: 50, mean graph_run_ms: 1308.8
[run_orange] vs host_seed2.png: PSNR 20.11 dB, cos 0.97028
```

| Metric | Value |
|---|---|
| UNet calls | 50 (25 steps × CFG 2), all on the board, no fallback, `aot_fallbacks=0` |
| board input crc per call | 50/50 MATCH |
| cos of one call against onnxruntime | lowest 0.999972, mostly 0.999999 |
| `graph_run` of one UNet | 1295–1320 ms, mean 1308.8 ms (of which the 258 AIE launches ≈ 758 ms, 2.94 ms each) |
| wall clock per call | 31–39 s, almost all of it the netload of the 650 MB ELF, not compute |
| whole image | 1822 s: UNet 1814 s, text encoder 0.23 s, VAE 0.75 s (these two on the host) |

Left: generated on the board. Right: generated on the host by onnxruntime (fp32) with the same parameters:

![Board vs host](tiny-sdm-unet-orange-vs-host.png)

The two images have the same composition and colors. The whole-image PSNR is only 20 dB because the weights on the AIE are bf16: each step's error (per-step cos ≈ 0.99999) accumulates and grows over the 25 denoising steps, so details (texture, background stripes) shift. A per-call cos ≥ 0.99997 is the criterion for "the board computed correctly"; the whole-image PSNR only shows whether it drifted off.

**Why the wall clock is 30 minutes, not 50 × 1.3 s ≈ 65 s.** Today every UNet call netloads the whole ELF (including 0.65 GB of weights) onto the board again, only to change 250 KB of input. To bring one image down to about a minute, the ELF has to stay resident on the board and each step only transfers inputs and outputs (that is also the next thing to do).

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `apppaltest` does not move, prints `[devlock] waiting` | the board is in use by someone else (e.g. the team's sprint). It queues automatically and continues once it gets the lock within `--netload-wait` |
| `elf_size … exceeds staging 98566144` | the board still has the old netboot supervisor; switch to the streaming version |
| the KCO kernel fails to link during the build (`__aiehlc_tm_anchor is undefined`) | the aiehlc is not the one built from this branch. Point `AIEHLC_BIN` at `$T/build/aiehlc` |
| with KCO on, the board hangs at the 4th launch (`wait_io TIMEOUT`) | same as above: an old aiehlc without the 6776083 fix |
| the build fails with errors about `thirdparty/alib`, or two builds break each other | the two builds share one alib. Use `link-deps … --private-alib` in the worktree, or don't build concurrently |
| `[DEBUG]` prints inside result lines, the regex does not match | `apppaltest`'s debug output; strip it first with `grep -v DEBUG`; it can also land in the middle of a line (see the `readout_crc_ok=0` entry below) |
| the image is blurry | too few steps (4) or a poor prompt; use 25 steps and the prompt above |
| `STEP k=0 rc=4`, the report says `readout: 16384 B of output (need 236544 B)` | the runner does not know the output shape and defaulted to the first input's (ehs) shape. Add `--out-shape 1,4,32,32` (`run_orange.sh` already does) |
| the first steps are fine, then one step gives `rc=4 … readout_crc_ok=0` while `board_crc32` is MATCH | the board computed correctly and the readback broke: the host's `[.. DEBUG] main: program_done detected…` print landed in the middle of an `AIO_D` line, splitting the hex in two, so the dump crc does not match. Use the runner with the fix (`RE_DEBUG` removes DEBUG fragments in the middle of a line and joins the split line back) |
| `STEP … cos_OK=0` | look at that call's `calls_s2/call_<k>/console.log`: does the input crc MATCH, and is there a `CMP … PASS` |

---

## Next steps: where to change things

| To do this | Change |
|---|---|
| put a different set of layers on the AIE | `partition_p4a.json`, or regenerate it with `src/aiegraph/autopart.py` |
| change how the gemm_kacc kernel is written or tiled | [`src/aiednn/gemm/gemm_kacc_kernel.cc`](../../src/aiednn/gemm/gemm_kacc_kernel.cc) (kernel template, `unet_aie.KACC_KERNEL`) and `kacc_geom()` in `unet_aie.py` (tiling) |
| change flash-attention | [`src/aiednn/attention/fa_kernel.cc`](../../src/aiednn/attention/fa_kernel.cc) and [`fa_host.cc`](../../src/aiednn/attention/fa_host.cc) (`fa_attn.FA_KERNEL` / `FA_HOST`) |
| benchmark a single kernel | `kacc_bench.sh --gemm` / `--bmm` |
| see where the time goes | the `LAUNCH split` and `PROF` lines in the board log |

Today in step 5, apart from loading, converting and linking, the offload is done by `build_unet.py` with regex rewrites of the generated `graph_driver.c`, not fully through aiegraph. The plan to make it pure aiegraph calls is in [`docs/plans/2026-11-16-aiegraph-group-offload-design.md`](../../docs/plans/2026-11-16-aiegraph-group-offload-design.md).

Not done yet: the Norms other than softmax (GroupNorm, LayerNorm) are still on the A78 (`--aie …,norm` is on the `unet_m3_int` branch), conv's im2col is still on the A78, data between layers always goes through DDR, every launch is synchronous, and only 16 of the 144 tiles are used.
