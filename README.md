# DeepSeek V4.1 Flash from several drives, for Gufo

Run DeepSeek V4.1 Flash `UD-Q4_K_XL`, 269 GiB of routed experts, on a 128 GB AMD Strix
Halo by reading the experts from up to eight SSDs at once.

This is a [Gufo](https://github.com/gufo-org/gufo) source extension. It is Gufo's own
DeepSeek V4.1 engine with a different expert store: each expert is split over all the
drives, so every cache miss is read from all of them in parallel. Output does not change.

| `UD-Q4_K_XL`, DSpark, greedy | 12 chat prompts | Coding-agent replay |
| --- | ---: | ---: |
| Gufo, 1 drive | 11.1 tok/s | 14.1 tok/s |
| Gufo, 2 drives (expert-tails file) | 15.4 tok/s | 19.5 tok/s |
| **4 drives** (2 internal NVMe, 2 USB4) | **20.4 tok/s** | **25.7 tok/s** |

December 2026, decode speed. The rows come from separate runs, and the 4-drive build had
other changes too, so not all of the gain is from the drives. More in [Results](#results).

With one drive, or a build that mostly fits in memory, use Gufo's built-in engine.

> [!IMPORTANT]
> **Pass the model's directory, not its `.gguf` file.** Gufo's built-in engine takes every
> DeepSeek V4.1 `.gguf` file, and it ignores stripes. This extension takes a directory that
> holds one DeepSeek V4.1 model:
>
> ```sh
> gufo serve llm --model /models/UD-Q4_K_XL/ ...                     # this extension
> gufo serve llm --model /models/UD-Q4_K_XL/...-00001-of-00009.gguf  # Gufo's built-in engine
> ```

## Quick start

You need Linux, a Strix Halo with 128 GB, and Gufo's
[memory settings](https://github.com/gufo-org/gufo/blob/main/docs/install/host.md#memory-settings).
The stripes take 269 GiB in total, on top of the 472 GiB model.

**1. Build Gufo with the extension:**

```sh
git clone -b feat/multi-drive-store https://github.com/franzmoca/ds41-gufo-extension
cd ds41-gufo-extension
nix build    # ./result/bin/gufo
```

It needs the expert cache interface from
[gufo-org/gufo#2627](https://github.com/gufo-org/gufo/pull/2627). Until that merges,
`flake.lock` pins the PR's branch.

**2. Download the model and the DSpark drafter:**

```sh
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include "UD-Q4_K_XL/*" --local-dir /models
hf download Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF \
  DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf --local-dir /models
```

**3. Pack one stripe per drive**, with weights proportional to each drive's direct read
speed (see [Choosing the split](#choosing-the-split)):

```sh
M=/models/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf
nix run .#pack-stripes -- \
  --model "$M" \
  --stripe-out /mnt/nvme0/ds41.expert-stripe.0 \
  --stripe-out /mnt/nvme1/ds41.expert-stripe.1 \
  --stripe-out /mnt/usb4a/ds41.expert-stripe.2 \
  --stripe-out /mnt/usb4b/ds41.expert-stripe.3 \
  --weights 39,31,15,15 --rank-inc runtime/expert_rank.inc --verify 200
```

This runs [`tools/ds41/pack_expert_tails.py`](tools/ds41/pack_expert_tails.py) from this
repository. Without Nix, run the script with Python 3 and NumPy.

**4. Link the stripes beside the first shard**, numbered from 0 in packing order:

```sh
ln -s /mnt/nvme0/ds41.expert-stripe.0 "$M.expert-stripe.0"
ln -s /mnt/nvme1/ds41.expert-stripe.1 "$M.expert-stripe.1"
ln -s /mnt/usb4a/ds41.expert-stripe.2 "$M.expert-stripe.2"
ln -s /mnt/usb4b/ds41.expert-stripe.3 "$M.expert-stripe.3"
```

**5. Serve:**

```sh
./result/bin/gufo serve --host 127.0.0.1 --port 8080 --sessions 1 \
  llm --model /models/UD-Q4_K_XL/ --context 32768 --stream-experts \
  --speculative dspark \
  --dspark-model /models/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf
```

The log should name every stripe:

```text
[ds41] expert stripe ....expert-stripe.0 (v2, ranked): 104.94 GiB, [0%..39%] of each expert
[ds41] expert stripe ....expert-stripe.1 (v2, ranked): 83.32 GiB, [39%..70%] of each expert
```

No such lines means the built-in engine is running, or the links are missing. While
serving, the log also reports each drive's read speed and how busy it was.

## HaloTQ layers

Put these beside the GGUF shards, as files or links:

| Files | Replace |
|---|---|
| `layer_NN.htq` and `layer_NN.meta.json` | The routed experts of layer NN |
| `layer_NN_attn.htq` and `layer_NN_attn.meta.json` | `attn_q_b`, `attn_output_a` and `attn_output_b` of layer NN |

- **Any layer without a file keeps its GGUF weights.** The log says how many layers
  use HaloTQ.
- **All files must come from one recipe.** A file that doesn't fit is refused.
- **Pack new stripes** after adding or removing expert files, with the same command as
  above. The `.htq` files must stay beside the GGUF, because the stripes hold no row
  scales. Attention files don't affect the stripes.
- **Needs `--stream-experts`.** Two PCs aren't supported.

## Choosing the split

- **Measure each drive** with direct reads: `fio --name=r --filename=FILE --readonly
  --rw=randread --bs=512K --iodepth=32 --ioengine=io_uring --direct=1 --runtime=10
  --time_based`. Use the results as `--weights`.
- **Adjust from the server log.** The busiest drive sets the pace. On our drives, moving
  from `41/34/12.5/12.5` to `39/31/15/15` made chat 4.7% faster and the agent replay 3.0%.
- **Prefer TLC drives.** A QLC drive is fast only while its stripe stays in the drive's
  SLC cache, so give it a small share.
- **If a drive gets slower over time,** delete its stripe, run `fstrim` on the mount, and
  copy or pack the stripe again. This brought our QLC drive from 1.5 back to 2.5 GB/s, and
  chat from 16.8 to 20.2 tok/s. `--stripe-only INDEX` packs a single stripe again.
- **File systems:** on btrfs the packer turns off copy-on-write for the stripes. On XFS or
  ext4, mount with `noatime,discard`.

## Results

Strix Halo (`gfx1151`, 128 GB), DeepSeek V4.1 Flash 1214 `UD-Q4_K_XL` with the `MXFP8`
Engram and Lucebox's `Q2K-Q4K` drafter, one session, greedy. Chat is 12 prompts of 256
output tokens. The agent replay is a recorded 14-request coding-agent session. Replies are
identical within each comparison.

The internal drives are a Samsung 990 PRO and a KIOXIA Exceria Basic. The other two, a
Micron 2400 and a Samsung 970 EVO Plus, sit on separate USB4 controllers. These runs
ordered the experts by a recorded usage histogram, not the built-in ranking.

### Three and four drives

One build, two runs per setup:

| Drives and split | Chat prompt | Chat decode | Agent decode |
| --- | ---: | ---: | ---: |
| 3 (`47/39/14`, with the 970 EVO Plus) | 1,831 ms | 18.76 tok/s | 23.75 tok/s |
| 4 (`41/34/12.5/12.5`) | 1,626 ms | 19.66 tok/s | 24.92 tok/s |
| **4 (`39/31/15/15`)** | **1,551 ms** | **20.43 tok/s** | **25.75 tok/s** |

### From two to four drives

These rows come from different builds, so they include other improvements:

| Setup | Filling the cache at startup | Cold ~15K-token prefill | Chat prompt | Chat decode |
| --- | ---: | ---: | ---: | ---: |
| 2 drives, tails file | 12.6 s | 652 tok/s | 2,540 ms | 17.00 tok/s |
| 2 drives, packed files | 8.6 s | 713 tok/s | 2,295 ms | 17.23 tok/s |
| 3 drives (`47/39/14`, with the Micron) | 6.8-7.3 s | 734-756 tok/s | 2,031 ms | 18.67-18.70 tok/s |
| 4 drives (`39/31/15/15`) | 6.1 s | not measured | 1,551 ms | 20.42-20.44 tok/s |

### This extension

The first two tables were measured on
[`perf/ds41-streaming-ports`](https://github.com/franzmoca/gufo/tree/perf/ds41-streaming-ports),
the Gufo fork this store comes from. The extension performs the same, with four drives, two
runs each in mirrored order and 6 chat prompts (December 27, 2026):

| | Fork `eb23d3def` | Extension `8dbf37a` |
| --- | ---: | ---: |
| Chat decode | 20.32 tok/s | 20.39 tok/s |
| Agent decode | 25.00 tok/s | 24.78 tok/s |
| Chat prompt | 1,658 ms | 1,649 ms |
| Agent prompt | 2,487 ms | 2,478 ms |

## How it works

- **Stripes.** Each stripe file holds the same share of every expert. Experts are stored
  most used first, so filling the cache at startup reads each drive almost sequentially.
- **Startup and long prompts** read in bulk with `io_uring`, one reader per drive. Three
  drives reached 16.7 GB/s, 96% of what `fio` measures on them.
- **Decode** sends each read to the least loaded drive for its share, keeps the drives
  awake between bursts, and reads straight into the cache.

## Options

| Option | Effect |
| --- | --- |
| `--stream-experts` | Stream experts from the drives; automatic when the model does not fit in memory |
| `--expert-cache-bytes N` | Cap the expert cache. By default it takes the free memory except about 2 GiB, so cap it if you need memory for other work |
| `--dspark-model PATH` | DSpark drafter for `--speculative dspark` |

Gufo's own options work as usual, such as `--mmproj` for images, `--lora`, and
`--cache-disk DIR` to keep prompt-cache checkpoints across restarts.

Files the server looks for beside the first shard (`MODEL` is its full name):

| File | Use |
| --- | --- |
| `MODEL.expert-stripe.0` to `.7` | The stripe set |
| `MODEL.expert-tails`, `MODEL.expert-heads` | A two-drive set, used only without stripes |
| `MODEL.expert-histogram` | Optional expert usage counts, used instead of the built-in ranking to fill the cache |

## Limits

- Only `UD-Q4_K_XL` has been run with this version. Other builds that Gufo's DeepSeek V4.1
  engine supports should load too.
- Image input and LoRA adapters have not been run with this version.
- Version 0.7.0 was a different engine. Its direction adapters (`--adapter`),
  `--exact-prefill`, and support for the ISTA, `IQ1` and expert-pruned builds are not in
  this version; use [v0.7.0](https://github.com/franzmoca/ds41-gufo-extension/tree/v0.7.0)
  for those.

## Documentation

- [Fork experiment log](https://github.com/franzmoca/gufo/blob/perf/ds41-streaming-ports/docs/internal/models/deepseek-v4.1-flash/EXPERIMENTS.md):
  what was tried for this store, kept and rejected.
- [UPSTREAM.md](UPSTREAM.md): source layout, and how to import a newer Gufo.
- [Tools](tools/README.md), [CHANGELOG.md](CHANGELOG.md), and [AGENTS.md](AGENTS.md) for
  contributors.
- [docs/](docs/) describes v0.7.0 and is kept as a record of its measurements.

[Report bugs here](https://github.com/franzmoca/ds41-gufo-extension/issues). Maintainer:
Francesco Moca ([@franzmoca](https://github.com/franzmoca)).

## License

MIT ([LICENSE](LICENSE)). Code derived from DS4 keeps its license
([LICENSE.ds4](LICENSE.ds4)), code copied from Gufo keeps Gufo's
([LICENSES/gufo.txt](LICENSES/gufo.txt)), the expert ranking comes from Xolotl
([LICENSES/xolotl-expert-rank.txt](LICENSES/xolotl-expert-rank.txt)), and the vendored
llama.cpp kernels are described in [VENDOR.md](kernels/rocm/mmq/VENDOR.md). Model weights
are downloaded separately under their own licenses.
