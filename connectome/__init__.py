<<<<<<< HEAD
"""The larval Drosophila antennal-lobe connectome as a trainable PPO policy.

- ``berck2016``: loads the Berck et al. (2016) connectivity tables in data/raw/berck2016/.
- ``graph``: builds the 140-neuron core graph (ORN inputs, projection-neuron readout).
- ``randomize``: degree- and sign-preserving shuffle used as the random-wiring control.
- ``policy``: the circuit as a Stable-Baselines3 actor (softplus rate units, Dale's law).
=======
"""Connectome actor: the larval antennal-lobe circuit of Berck et al. (2016) as a policy network.

berck2016.py reads the published connectivity tables, graph.py turns them into the
biological graph (or its degree-preserving shuffle, randomize.py), and policy.py
is the trainable network that PPO uses as the actor.
>>>>>>> 3b5d78364169291ffb520dd16b020dd1963d8864
"""
