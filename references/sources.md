# Sources and terms

The protocol combines physical tracing checks, two ink detectors, an image classifier for single Greek letters and optional language comparisons. These tools share inputs. Agreement across stages can reflect a shared error. Preserve the exact model revision, known exposure and source licenses in each review.

## Models

- [B2](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader) by mh0pe is CC BY-NC 4.0. The installer reconstructs four ONNX graphs from eight original Safetensors checkpoints. B2 was initialized from scratch. The [paired adapters](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired) use frozen B2 features and have their own [training manifest](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader-paired/blob/main/training_manifest.json).
- Across the original folds, the [training replay](https://huggingface.co/mh0pe/vesuvius-b2-greek-letter-reader/blob/main/training_manifest.json) includes Paris 4 and auxiliary examples from PHerc. 172, 139, 9B, 500P2, 814, 841, 343, 343P, 306B and 211. Each fold used some Paris 4 material. An exclusion from direct sampling cannot establish independence from earlier teachers.
- [Reader V3](https://huggingface.co/domenicor046/reader-v3) by Domenico Russo uses MIT. His [Reader V5](https://huggingface.co/domenicor046/reader-v5) weights use CC BY-NC 4.0. Follow the author's warning about training for the 3D Ink Detection prize. The skill takes prepared maps from these readers.

## Texts and scans

The language workflow builds word counts, a character model and an optional passage index from local inputs. Synthetic data test the mechanics only. A different corpus or set of widths changes the scoring. Preserve the edition credits and check the license of each text before use or redistribution. Potential sources include [DCLP and LDAB](https://papyri.info/), [Perseus](https://github.com/PerseusDL/canonical-greekLit) and [First1KGreek](https://github.com/OpenGreekAndLatin/First1KGreek). Derived files can retain source material or carry share-alike obligations.

Consult the [Vesuvius Challenge data terms](https://scrollprize.org/data), [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084), [publication guidance](https://scrollprize.org/faq) and any source-specific notice, including [Paris 4](https://scrollprize.org/data_browser/PHercParis4). Technical access does not grant permission to redistribute source imagery, locations or unpublished readings. Prize eligibility requires a separate review. The licenses above apply to their respective assets.
