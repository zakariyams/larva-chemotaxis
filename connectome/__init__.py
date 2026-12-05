"""The larval Drosophila antennal-lobe connectome as a trainable PPO policy.

- ``berck2016``: loads the Berck et al. (2016) connectivity tables in data/raw/berck2016/.
- ``graph``: builds the 140-neuron core graph (ORN inputs, projection-neuron readout).
- ``randomize``: degree- and sign-preserving shuffle used as the random-wiring control.
- ``policy``: the circuit as a Stable-Baselines3 actor (softplus rate units, Dale's law).
"""
