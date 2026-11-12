# Design card: EndLink (binning-v2)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| MetaBAT2 | 0.267 | 0.250 |
| VAMB | 0.167 | 0.125 |
| SemiBin2 | 0.125 | 0.125 |
| QuickBin | 0.316 | 0.333 |
| CONCOCT | 0.182 | 0.125 |

QuickBin explains the largest share of this tool's components alone (0.333).

## Outside the library

RUS is 0.292: the slot-weighted share of this tool's components whose method no reference tool uses.

The reference tools score 0.429 to 0.714 against each other; this tool is below that range. Leave-one-out RUS of each reference, scored against the other references: MetaBAT2 0.429, VAMB 0.625, SemiBin2 0.438, QuickBin 0.714, CONCOCT 0.500. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.000, related_in_field 0.167, textbook 0.125, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| noise_model | `noise_model/depth_uncertainty/sampling_error_of_mean/cluster_standard_error` | textbook | Standard error of a mean and the delta method (standard statistics). | src/binner.cpp:1367-1367; src/binner.cpp:1368-1368; src/binner.cpp:1392-1392 |
| distance | `distance/heuristic_distance/weighted_feature_distance/hand_weighted` | related_in_field | MetaBAT 2 (Kang et al. 2019) joins a tetranucleotide score and an abundance score in a weighted geometric mean with a weight set by the number of samples; the ontology method is a sum with hand-set weights. | src/binner.cpp:1045-1046; src/binner.cpp:1103-1103; src/binner.cpp:1103-1107 |
| auxiliary_evidence | `auxiliary_evidence/sequence_overlap/end_overlap_links/exact_suffix_prefix` | related_in_field | No binner of this file computes suffix-prefix overlaps of contig ends from the sequences. GraphBin (Mallawaarachchi et al. 2020) uses adjacency of contigs in the assembly graph to refine bins; it takes the links from the assembler and does not compute overlaps, so version 2 maps it to assembly_graph/graph_label_propagation and keeps it here only as the closest related use. | src/binner.cpp:541-541; src/binner.cpp:527-529 |

## Not measured

No unmapped items.

No absent slots.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: claude-sonnet-5-5, prompt version not recorded, 92 anchors checked against the source.
- Mapper: claude-opus-5-5, prompt version not recorded.
- Ontology: ontology_v2.yaml, version 2, sha256 5a37c13c698f.
- Reference library: binning_sota_v2 (MetaBAT2, VAMB, SemiBin2, QuickBin, CONCOCT).
- Prior-art file: prior_art_v2.yaml, version 2, status draft.
