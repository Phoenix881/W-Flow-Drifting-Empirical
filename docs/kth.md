> Historical kit instructions. The commands below assume the original standalone training kit. For the public repository, use the [reproduction guide](training.md).

# Run the six-action KTH video queue

Use a native Apple Silicon Mac with macOS 14+, Python 3.14, Git, internet access and at least 5 GiB free. Connect power. The kit includes the Python dependency locks. Setup installs prebuilt ARM64 wheels, including the FFmpeg decoder, into a local virtual environment. From the directory containing the ZIP run:

```sh
unzip kth-training-kit.zip
cd kth-training
./kth.sh setup
caffeinate -i ./kth.sh train
```

**The last command does the entire job.** It acquires and verifies six official KTH archives, builds the clip cache, trains W-Flow and Drifting serially to 20,000 updates each, scores the final checkpoints on held-out subjects, generates GIF galleries and prints the results ZIP path and its SHA-256. Copy that ZIP back to the researcher. Initial download and preprocessing require additional time. Keep the extracted directory for continuation.

- Use `./kth.sh status` in another terminal for both jobs' last committed update. Ctrl-C stops at the next update boundary. Relaunch the identical command to resume. After loss of power, at most the updates since the last atomic checkpoint must be replayed. Leave the code, device, source cache and environment consistent across attempts.
- `./kth.sh prepare` runs just data preparation and writes local fixed validation galleries in `data/kth/real-32.gif` and `real-64.gif`. Rows are boxing, hand clapping, hand waving, jogging, running and walking. Columns are scenarios 1–4. `./kth.sh plan` prepares data and resolves the production IDs without training.
- Optional bounded trials use `./kth.sh pilot` (8 × 32², 300 updates each) and `./kth.sh benchmark` (16 × 64², 1,200 updates each, capped at five minutes per method). Both use validation subjects and export automatically. Run one queue at a time. All commands default to MPS and report a missing device or enabled operator fallback explicitly. Append `--device cpu` to setup and queue commands for a separate CPU queue.
- For a preselected longer budget run `caffeinate -i ./kth.sh train --budget 35000` or `--budget 50000`. These commands skip completed stages and restore the parent generator, Adam and RNG streams. Record the chosen endpoint before viewing its test results. Use validation learning curves and GIFs for decisions. Label a later extension chosen after viewing test results as exploratory.
- Production saves latest every 250 updates and retains every 1,000 with an eight-clip animated gallery. Checkpoint filenames count updates within a stage. GIF names and log field `global_step` count updates since initialization. The two-hour per-method per-stage cap is cumulative. A timeout, hash mismatch or numerical failure is reported with its cause. Preserve the directory for diagnosis. Low disk space is checked before the queue and during each runner attempt.
- To rebuild final reporting or the transfer after training, use `./kth.sh evaluate` or `./kth.sh export` with the same budget and device. For a pilot add `--profile pilot`, or `--profile benchmark` for the larger bounded trial. Use the printed SHA-256 to check the transfer with `shasum -a 256 FILE.zip`. Each export contains the source snapshot, cache/clip provenance, config, status, metrics, reports, GIFs, portable and retained weights, and a per-file hash index. Raw videos stay on the training machine.
- `--representation pixels` selects the raw RMS-scaled reference objective for both methods and creates separate run IDs. The default uses pixels, local frame differences and dark foreground contrast. The independent action reader reports predicted coverage only if it clears its subject-disjoint validation criteria. Review actual clips and temporal controls alongside its results.

After unzipping the results, the inference API works in the kit environment without the original dataset. Replace the checkpoint path below with a returned generator. The tensor is CPU FP32 in [0,1], ordered as batch, time, height, width.

```python
from src.kth.model import generate, load_generator
from src.kth.evaluation import gif

model = load_generator("RUN_ID/generator.pt", device="cpu")
clips = generate(model, n=8, seed=4226)
gif("samples.gif", clips, stride=32 // model.frames)
```

KTH permits non-commercial use and requests citation of Schuldt, Laptev and Caputo, *Recognizing Human Actions: A Local SVM Approach* (ICPR 2004). [Dataset and terms](https://www.csc.kth.se/cvap/actions/)
