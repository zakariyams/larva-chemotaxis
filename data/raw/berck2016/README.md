# Larval antennal-lobe connectivity tables (Berck et al. 2016)

These two files are supplementary files 1 and 2 of:

> Berck ME, Khandelwal A, Claus L, Hernandez-Nunez L, Si G, Tabone CJ, Li F,
> Truman JW, Fetter RD, Louis M, Samuel ADT, Cardona A (2016).
> The wiring diagram of a glomerular olfactory system. *eLife* 5:e14859.
> https://doi.org/10.7554/eLife.14859

| File | Content | SHA-256 |
| --- | --- | --- |
| `elife-14859-supp1-v2.xlsx` | Left antennal lobe: synapse counts, rows presynaptic, columns postsynaptic | `a8f40543e7e21917ed461cfca1abefc7c91611575ce5b665b953b78c420c938b` |
| `elife-14859-supp2-v2.xlsx` | Right antennal lobe: same layout | `ac8c390cfe6268d8111de881e9f80374baa691dbb5d4b7525dd350447e27d99e` |

## License

© 2016 Berck et al. The files are distributed under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
They are included here **unmodified**, exactly as downloaded from the article's
"Figures and data" page (https://elifesciences.org/articles/14859/figures).
They are not covered by this repository's MIT License, and the original authors
do not endorse this project.

## How this project changes the data

The files themselves are untouched. When loading them, `connectome/berck2016.py`
and `connectome/graph.py` merge split dendrite/axon compartments, join the left
and right lobes into one circuit, keep the 140 core antennal-lobe neurons, add
excitatory/inhibitory signs from the paper and convert synapse counts into
initial connection weights. The full list of steps is in
[`explanation.md`](../../../explanation.md) ("From the published data to our network").

To check the files against the paper, run:

```bash
python -m experiments.inspect_berck2016
```
