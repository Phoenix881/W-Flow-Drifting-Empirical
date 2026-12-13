# Checkpoints and provenance

The website and notebook use these files directly. Leave the ZIPs compressed.

| Experiment | Included inference weights |
|---|---|
| Synthetic | [54 production runs](../results/m3/evidence/index.csv), steps 100, 4,500 and 9,000 |
| MNIST original | [6,000](mnist-6000/), ordinary |
| MNIST V2 | [20,000](mnist-20000.zip) and [95,000](mnist-95000.zip), ordinary and EMA |
| KTH V2 | [90,000](kth-90000.zip), ordinary and EMA |

All entries include W-Flow and Drifting. The final visual bundles include the independent classifiers and official reports. The [MNIST selection](../results/m6/reports/mnist-official.json) and [KTH selection](../results/m6/kth-test/official.json) identify the original training states. The [receipts](registered/) record both the compact archive digest and its original source digest. The [evaluation records](../results/m6/evidence.json) retain the original experiment paths as provenance.

The compact bundles contain inference data. Synthetic files retain model tensors and configuration at the original training steps. Visual generator and classifier files are byte copies of the original portable exports. Their training manifests are reduced to fields relevant to inference. The archive checksums differ from the original full training bundles. The public format omits optimizer state, raw observations and internal transfer logs. Use the public bundles with the app and notebook. Training continuations require original training states.
