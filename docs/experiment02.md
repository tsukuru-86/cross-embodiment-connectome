# Experiment 02 proposal

1. Validate sensory and DN readout maps before expanding neural model size.
   Use left/right looming interventions, response latency, sign consistency,
   gain sweeps and held-out obstacle layouts. Separate sensory sensitivity from
   effective avoidance. Compare topology-preserving and degree-preserving shuffled
   graphs, zero-recurrence and no-noise ablations, matched small RNN/SNN controls.
2. Increase independent training seeds and learning duration; report paired
   held-out effect sizes and uncertainty. Keep graph and input mapping fixed when
   assessing readout plasticity. Test reward hacking by staying motionless.
3. Run scalar-beacon seeking with low starting battery, a curriculum and separate
   metrics for approach, landing, charge completion and departure. Contact charging
   hardware in simulation is already available; successful foraging must be
   learned and measured, not presumed from beacon sensitivity.
4. Add a quadruped body adapter behind the same ActionIntent. Compare frozen
   drone-trained readout, fresh readout, and limited adaptation using identical
   environment-level sensory meanings. Report morphology-specific unreachable
   action directions. Hexapod/spider embodiments follow the same interface.
5. Only then expand toward more CNS cells, richer optic flow and better
   transmitter/receptor dynamics. Benchmark CPU first; introduce MPS/JAX only
   after a measured bottleneck justifies the added dependency.
