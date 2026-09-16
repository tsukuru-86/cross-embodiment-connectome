# MaleCNS integration and scientific boundaries

## Source and current release

Checked 2026-09-16. The [official project site](https://male-cns.janelia.org/)
announces v1.0 (2026-06-08) and the paper publication (2026-09-03).
The [official download page](https://male-cns.janelia.org/download/) distributes
the neuron annotation, connection-count and predicted neurotransmitter tables
used here under CC BY 4.0. Attribution: MaleCNS collaboration, FlyEM/HHMI Janelia,
University of Cambridge, MRC LMB and Google Research; Berg et al.

The importer uses public HTTPS downloads, with no API key. `neuprint-python`
and `neuprintr` are the recommended query clients; [natverse/malecns](https://github.com/natverse/malecns)
adds dataset conveniences. The [authors' supplemental repository](https://github.com/flyconnectome/2025malecns)
provides sensorimotor flow and DN/AN cluster annotations. These are data/query
tools, not validated drone controllers. Experiment 01 implements its own small
rate model rather than treating an unrelated learned network as MaleCNS.

Raw input schemas are inspected by the importer: `bodyId` identifies neurons;
`body_pre`, `body_post`, `weight` give directed segment-to-segment synapse
counts; `consensus_nt` supplies an aggregate transmitter prediction. Annotation
`type`, `somaSide`/`rootSide`, `superclass`, `class` remain tied to original IDs.
Large neuron IDs are never used as dense matrix offsets.

## Extracted graph

The checked-in processed graph contains **6,033 neurons and 704,549 directed
connections**: all 1,314 `descending_neuron`, all 2,950 `class=CX`, 1,257 selected
visual neurons, and 512 strongest central-brain bridge neurons touching this
seed set. Selected visual types: LC4, LPLC2, LC6, LPLC1, LC22, MeTu1, MeTu2a,
MeTu3a/b/c. Every positive connection between the selected IDs is retained;
missing external neurons and their connections are omitted. No edges are
invented, rewired or thresholded by an additional synapse-count cutoff.

The central complex (CX; including ellipsoid body, fan-shaped body, protocerebral
bridge and noduli) is relevant to heading/navigation. EPG/PFL-related circuits
have experimental support for heading-to-steering transformations in flies
([Westeinde et al., Nature 2024](https://www.nature.com/articles/s41586-024-07039-2),
[Mussells Pires et al., Nature 2024](https://www.nature.com/articles/s41586-023-07006-3)).
This motivates preserving CX; it does not validate our arbitrary drone mapping.
LC4/LPLC2 and MeTu visual projection populations offer a tractable input stage;
we do not recreate retina, optic-flow computation or complete visual processing.
DNp01 bodyId 10001 is an example retained descending cell. The validation script
reports actual type IDs, group-to-group edges and visual-to-DN reachability.

`data/processed/malecns_v1.json` contains source URLs, byte sizes, SHA-256 hashes,
selection details, counts, licence, transformations and graph checksum. Rebuild
with `PYTHONPATH=src .venv/bin/python -m cec.connectome --download --rebuild`.
Raw downloads occupy about 1.1 GB; the compressed derived graph is about 3 MB.

## Dynamics and artificial mapping

For rates r, adaptation a and drive u:

```
tau_r dr/dt = -r + clip(tanh(0.16 + g W r + B u - 0.35 a + neural_noise), 0, 1)
tau_a da/dt = (r - resting_reference) - a
```

The code integrates each relaxation with an exponential step. W is a SciPy CSR
matrix, with postsynaptic rows and presynaptic columns. Each row's absolute
incoming sum is normalized to at most one, preserving within-row count ratios.
GABA, histamine and glutamate are modelled as negative; other/unclear transmitters
are positive. This is an explicit simplification: glutamatergic sign depends on
receptors, and unknown predictions, neuromodulation, delays and synaptic dynamics
are not resolved. Rates are dimensionless, not inferred firing rates in Hz.

Rays supply exp(-distance/1.5m) and looming-like approach signals to selected
visual cells. Anatomical side is retained; assignment of rays within a side is
artificial and not verified retinotopy. Proprioception, energy need, scalar beacon
and beacon change drive CX cells. Energy need increases beacon input salience
inside the neural model. No dock coordinates or bearing reach the brain.

Baseline activity and Ornstein–Uhlenbeck neural noise in CX/intermediate cells
produce variation. Noise is grouped by annotated cell type, never sampled as
an action or random walk. DNs receive these effects through actual connections.
32 DN pools and their mean activity form the 33 readout features; an explicitly
artificial, fixed-seed linear readout plus tanh produces bounded ActionIntent.
The current `adaptive` revision additionally removes an 8-second exponential
tonic average from the projected vertical drive, with vertical gain .75 instead
of the legacy .30. This suppresses persistent ascent bias without prescribing
an altitude or oscillation. It is an artificial readout choice, not evidence
for a biological fly vertical-control circuit. Historical `legacy` results
must not be pooled with this revision; checkpoints reject a mode mismatch.
DN pooling is an engineering decoder and must not be called a biological motor
code. Neither the initial readout nor the input electrodes are anatomically
validated. The recurrent-gain ablation checks that sensory effects do not
bypass the graph.

## Plasticity and conclusions that are permitted

Eligibility tracks DN presynaptic activity times readout fluctuation relative
to its recent mean. A reward-minus-running-baseline signal modulates eligibility:
`delta_readout = learning_rate * dt * reward_advantage * eligibility`.
Weights remain within ±0.5 of their initialization. This is a bounded,
reward-modulated covariance/Hebbian experiment, not backpropagation, full-CNS
plasticity, proven policy-gradient learning or a claim of biological fidelity.

Training and evaluation use disjoint environment seeds. Evaluation disables
plasticity; fixed and learned policies receive paired environment and neural
seeds. A negative/null learning outcome is retained. Mere weight change,
sensory responsiveness or collision-free hovering is not evidence of learned
avoidance or useful embodiment transfer. Compare coverage/distance as well as
collisions to expose immobility as a false success. Future studies need many
more replicate seeds, degree-preserving shuffled graphs, matched small RNN/SNN
controls, calibrated sensory/readout maps and transfer to another body.
