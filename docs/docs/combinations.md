# Configurator

> Every search strategy can be read out by every readout. Pick a task family, a search and a readout to get the package call and the paper's numbers for that combination, or a note that the paper did not measure it.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

> **Interactive animation: Configurator.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations/> to watch it step by step (offer this link to the user when they want to see how it works).

The same view at full width is on the [Combinations](https://ukplab.github.io/RecursiveDenseRetrieval/combinations/) page.

**All measured combinations· sortable, per suite**

| Search | Readout | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |  | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tree RDR(H, 3) H=4 | + Assembly | 79.62 | 23.63 | 49.29 | 79.20 | 57.94* | Table 1 |
| Tree RDR(H, 3) H=4 | + recovery (z-agreement) | 81.45 | 25.28 | 40.66 | 77.89 | 56.32 | Tables 1, 19 |
| Tree RDR(H, 3) H=4 | Path product + recovery | 79.91 | 24.24 | 41.68 | 79.18 | 56.25 | Table 19 (A+R) |
| Tree RDR(H, 3) H=4 | Recovery view alone | 80.47 | 24.73 | 40.31 | 76.22 | 55.44 | Table 20 |
| Tree RDR(H, 3) H=4 | Global, selected docs only (B) | 80.14 | 25.28 | 38.00 | 77.43 | 55.21 | Tables 19, 21 (B) |
| Tree RDR(H, 3) H=4 | Global readout · as in RDR (primary) | 80.14 | 25.28 | 37.78 | 77.41 | 55.15 | Tables 1, 30 |
| Beam W=5 | Global readout | 80.27 | 25.60 | 37.57 | 76.01 | 54.86 | Tables 30, 33 |
| Tree RDR(H, 3) H=3 | Global readout | 79.91 | 24.07 | 36.34 | 78.15 | 54.62* | Table 15 |
| Beam W=10 | Global readout | 79.03 | 25.00 | 37.00 | 76.09 | 54.28 | Table 30 |
| Chain | Global readout | 80.72 | 23.13 | 37.70 | 74.09 | 53.91 | Tables 3b, 30 |
| Beam W=13 | Global readout | 78.59 | 24.32 | 37.11 | 75.50 | 53.88 | Tables 3b, 30, 33 |
| Tree RDR(H, 3) H=4 | B without root | 76.27 | 25.17 | 39.30 | 70.62 | 52.84 | Table 21 (B − root) |
| Tree RDR(H, 3) H=4 | Path product | 75.97 | 21.63 | 36.44 | 76.71 | 52.69 | Tables 3b, 19, 21 (A) |
| Tree RDR(H, 3) H=2 | Global readout | 75.90 | 21.78 | 33.19 | 76.05 | 51.73* | Table 15 |
| Breadth RDR(2, m) m=12 | Global readout | 71.23 | 20.38 | 32.77 | 73.30 | 49.42* | Table 15 |
| Tree RDR(H, 3) H=4 | Sequence sum · as in MDR's sequence score on the tree | 57.55 | 16.32 | 45.64 | 72.14 | 47.91 | Table 21 |
| Breadth RDR(2, m) m=39 | Global readout | 66.92 | 19.41 | 31.29 | 70.12 | 46.94* | Table 15 |
| Beam W=5 | Probability chain · as in BeamDR | 55.51 | 15.35 | 45.09 | 69.24 | 46.30 | Tables 3a, 33 |
| Chain λ=0.5 | Root interpolation | 64.91 | 20.77 | 31.29 | 64.38 | 45.34 | Table 30 |
| Beam W=5 | Sequence sum · as in MDR | 53.94 | 13.17 | 44.41 | 67.37 | 44.72 | Tables 3a, 33 |
| Chain λ=0.8 | Root interpolation · as in DC-PRF | 61.73 | 18.93 | 29.42 | 68.62 | 44.68 | Tables 3a, 30 |
| Beam W=5 | Path product | 58.89 | 16.87 | 28.63 | 66.83 | 42.81* | Table 33 |
| Beam W=13 | Path product | 58.74 | 16.87 | 28.63 | 66.83 | 42.77 | Tables 3b, 33 |
| Dense (root only) | Root ranking · as in single-vector dense retrieval (q₀) | 58.51 | 16.87 | 28.63 | 66.77 | 42.70 | Tables 1, 30 |
| Tree RDR(H, 3) H=4 | RRF (level-balanced) | — | — | — | — | 42.60 | Table 21 |
| Tree RDR(H, 3) H=4 | Post-order RRF | — | — | — | — | 41.86 | Table 21 |
| Beam W=13 | Probability chain · as in BeamDR | 48.17 | 12.23 | 41.30 | 60.81 | 40.63 | Tables 3a, 33 |
| Document-as-query | Global readout | 57.14 | 18.01 | 26.19 | 60.30 | 40.41 | Tables 3b, 32 |
| Tree RDR(H, 3) H=4 | RRF (flat) | — | — | — | — | 40.05 | Table 21 |
| Beam W=13 | Sequence sum · as in MDR | 47.12 | 9.54 | 40.86 | 58.41 | 38.98 | Tables 3a, 33 |
| Joint feedback m=3 | Joint vector (state) · as in ANCE-PRF | 49.35 | 21.14 | 32.17 | 49.93 | 38.15 | Tables 3a, 30 |
| Chain λ=0.2 | Root interpolation | 48.86 | 19.58 | 29.91 | 53.09 | 37.86 | Table 30 |
| Tree RDR(H, 3) H=4 | Borda | — | — | — | — | 37.20 | Table 21 |
| Chain | Terminal state | 36.27 | 17.46 | 28.98 | 46.06 | 32.19 | Tables 3b, 30 |
| Document-as-query | Post-order RRF · as in COR (without its LLM aspect queries) | 40.93 | 10.27 | 25.02 | 44.07 | 30.08 | Tables 3a, 32 |

* mean computed from the suite values; the paper prints no mean for this row.
