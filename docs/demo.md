# W-Flow Laboratory

Run `./demo.sh setup` once from the repository root, followed by `./demo.sh`. Open [the local website](http://127.0.0.1:7860). Use `./demo.sh --port 7861` for another port. The [README](../README.md) lists system requirements.

- **Overview** introduces the two methods and links to the labs.
- **Synthetic Lab** overlays generated points and a reference mixture. Choose the method, minority mass, dimension, training batch, training seed and checkpoint. The controls show available combinations. The plot displays the first two coordinates.
- **Image Lab** defaults to the 95k MNIST V2 EMA models. The original 6k and earlier 20k models are available for comparison. The maximum is 64 digits per method.
- **Video Lab** uses the 90k KTH V2 models. Each draw produces 16 grayscale frames at 64 × 64 and 12.5 fps. Generate up to eight clips per method. Use the individual MP4 or GIF downloads, or play the compact gallery. The real examples panel links to the source dataset.
- **Research Results** reads recorded measurements and links to evidence. Validation selected the models. The official tests use the chosen EMA weights.

**Generate samples** uses the displayed seed. **Resample** chooses another seed. Comparison mode uses matched noise. Toggle **Show predictions** to assess samples independently. Labels and confidence come from independent classifiers operating on native tensors. Predictions below 80% for digits or 70% for clips are flagged uncertain and included in frequency summaries. Changing the gallery view preserves every draw.

The live CPU timer measures generation separately from the classifier and encoding. Recorded costs on the dashboard come from the research machines. Selecting ordinary weights changes live outputs while the recorded V2 reports describe EMA weights.

If a checkpoint is unavailable, run `shasum -a 256 -c SHA256SUMS` from the root. Keep the model ZIPs intact. Restore missing or changed files from the original checkout and restart the app.
