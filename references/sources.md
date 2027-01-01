# Sources and terms

The protocol combines physical tracing checks, two ink detectors, an image classifier for single Greek letters and optional language comparisons. These tools share inputs. Agreement across stages can reflect a shared error. Preserve the exact model revision, known exposure and source licenses in each review. This repository's own source code is released under the MIT license ([`LICENSE`](../LICENSE)); external models, texts, and scans retain their own licenses listed below.

## Models

- [B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader) by mh0pe is CC BY-NC 4.0. The installer reconstructs four ONNX graphs from eight original Safetensors checkpoints. B2 was initialized from scratch. The [paired adapters](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired) (`818b80b7f3f3218e6b0068e7bbb709c21c5b1acd`, bundled as [`scripts/b2_adapters.py`](../scripts/b2_adapters.py)) use frozen B2 features (base manifest SHA-256 `dee02962ddc79cf44ad6d0fc3142fc809bac2db1a06ed77fb0f4894fbe7dbaba`, paired manifest SHA-256 `763b18983693e5a60fdd7eaa98f73a5dfb3e65f229eb77d933cbdcf216c2c438`).
- The [fine-tuned B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-finetuned) by mh0pe (1 January 2027, CC BY-NC 4.0) learnt further on 2,575 letters of rolled scrolls and on blank papyrus. Its page names the label sets, above all [HercuLabels](https://huggingface.co/datasets/Dreamskid/herculabels), and the versions that left out single scrolls. The kit doesn't install it, because its shares need their own table of chances.
- Across the original folds, the [training replay](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/blob/main/training_manifest.json) includes Paris 4 and auxiliary examples from PHerc. 172, 139, 9B, 500P2, 814, 841, 343, 343P, 306B and 211. Each fold used some Paris 4 material. An exclusion from direct sampling cannot establish independence from earlier teachers.
- [Reader V3](https://huggingface.co/domenicor046/reader-v3) by Domenico Russo uses MIT. His [Reader V5](https://huggingface.co/domenicor046/reader-v5) weights use CC BY-NC 4.0. Follow the author's warning about training for the 3D Ink Detection prize. The skill takes prepared maps from these readers.
- Display LUTs in [`kit/photocraft/photocraft.py`](../kit/photocraft/photocraft.py) reproduce PhotoCraft CLI `0.24.6` (SHA-256 `52b56b9ada552586711301e921ba45e5190b186b1c1097b86a9c98bb8e221755`).

## Ideas from other kits

The [run guards](run-guards.md) take up ideas from the [Villa Agent Toolkit](https://github.com/rk23/villa-agent-toolkit) by rk23, posted on 29 December 2026: a check before expensive runs, an audit with null controls, a blind panel and a table of losses by stage. The toolkit showed no license on 1 January 2027, so no text or code was taken from it. The tools here were written anew for letters on ink maps.

## Texts and scans

The language workflow builds word counts, a character model and an optional passage index from local inputs. Synthetic data test the mechanics only. A different corpus or set of widths changes the scoring. Preserve the edition credits and check the license of each text before use or redistribution. Potential sources include [DCLP and LDAB](https://papyri.info/), [Perseus](https://github.com/PerseusDL/canonical-greekLit) and [First1KGreek](https://github.com/OpenGreekAndLatin/First1KGreek). Derived files can retain source material or carry share-alike obligations.

Consult the [Vesuvius Challenge data terms](https://scrollprize.org/data), [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084), [publication guidance](https://scrollprize.org/faq) and any source-specific notice, including [Paris 4](https://scrollprize.org/data_browser/PHercParis4). Technical access does not grant permission to redistribute source imagery, locations or unpublished readings. Prize eligibility requires a separate review. The licenses above apply to their respective assets.
