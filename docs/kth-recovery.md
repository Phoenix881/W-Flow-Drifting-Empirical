> Historical kit instructions. The commands below assume the original standalone training kit. For the public repository, use the [reproduction guide](training.md).

# Recover the interrupted KTH V2 production run

Use the original training Mac and keep its extracted `kth-v2` folder, Python environment and run files in place. Put `kth-v2-recovery-kit.zip` **beside** that folder. From their parent directory run

~~~sh
unzip kth-v2-recovery-kit.zip
cd kth-v2-recovery
./recover.sh ../kth-v2 verify-recovery
caffeinate -i ./recover.sh ../kth-v2 train --budget 20000
~~~

Verification checks the original environment, committed checkpoint, complete failed log, dataset and both frozen networks. Training restores W-Flow at 3,000, repeats updates 3,001–3,250, and starts Drifting at 1 with the matched original seed. The 5,000 and 20,000 stages run in sequence. The final target is 20,000 cumulative updates per generator. The existing 24-hour allowance includes the failed attempt. The launcher reads the old kit and writes the new registry under `kth-v2-recovery/results/runs/kth-v2/`. If the original folder has a different name, substitute its path, quoted if necessary. A verification error gives the reason to stop.

In another terminal in the recovery folder, run `./recover.sh ../kth-v2 status`. To pause training, press Ctrl-C once and wait for the checkpoint message or process exit. Resume with the same train command and budget. A completed queue prints the validation ZIP path and SHA-256. Send both to the researcher. To recreate that validation export use `./recover.sh ../kth-v2 export --budget 20000`. Only after the researcher chooses the final budget, use `./recover.sh ../kth-v2 finish --budget 20000` to seal the official test endpoint. Use the recovery launcher for every stage of this lineage.

## What changed at the checkpoint

The failed M6 attempt committed through update 3,000 and logged another 250 training draws. Its update-3,250 diagnostic found an appearance self-plan row-marginal L1 error of 0.028034 against a 0.02 limit. The new W-Flow run inherits the first 3,000 updates of the fixed-80 solver. After the fork, training and fixed probes check both marginals of every group and both the real and independent generated transport plans. A failing plan is recomputed at 160, 320, 640 or at most 1,280 iterations with the same particles, costs and regularization. Nonfinite residuals or failure at the cap stop the run. Drifting uses the original objective and shares the revised diagnostic. Report the mixed solver history and the additional cost when comparing methods.

The original failed run remains archived. Its committed log prefix carries the original run ID. Each recovered return includes the ancestor config, failed manifest and uncommitted tail. The transfer audit reconstructs the original log hash and checks the paired training draws. The new manifests and configs identify the checkpoint and solver. Validation and held-out evaluation follow the original selection rules. Generation quality awaits the completed paired run.

The kit includes the full original evaluation and operating protocol in `docs/v2.md`.
