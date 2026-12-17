This folder contains concise notes on different parts of the methods, the literature, and the code workflow. Both papers (`papers/README.md`) draw on it.

Notes should remain short and targeted for specific purposes.

Notes should always reflect the most up-to-date details, implementations and logic. Old or outdated logic should be removed entirely.

| Folder | Contents |
|---|---|
| `methods/` | Methods shared by both papers: decision variables, objectives, epsilons, the re-evaluation ensemble and its forcing space, robustness thresholds, regret tolerances, the campaign at scale (`campaign_design.md`: N, draws, seeds, NFE, geometry, budget) |
| `methods/scenario_design/` | Methods of the scenario-design paper only: the experimental design, ensemble construction, hazard axes and selector, HF design metrics, ensemble size, hazard-support decomposition, transfer evaluation |
| `literature/` | Literature hub and topic notes (mirrors Zotero collection `ISYGLK35`) |
| `drb_context/` | Delaware River Basin regulations and NYC reservoir operations |
| `code_implementation/` | Implementation plans and environment setup |

`code_glossary.md` maps the prose vocabulary of `docs/terminology.md` to the names the code uses. Notes cite each other by file name, which is unique across `methods/`.
