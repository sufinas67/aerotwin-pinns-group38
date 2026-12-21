# Beam module: results and notes

Nondimensional units. True stiffness EI0 = 1 and taper = 0.5. All sensor data is simulated from the reference solution.

## Forward problem (stiffness known, no sensors)
| Quantity | Relative L2 error |
|---|---|
| deflection | 2.27e-4 |
| bending moment | 2.34e-4 |
| tip deflection | 2.44e-4 |

The physics loss and the built-in boundary conditions are sound.

## Inverse problem (stiffness unknown)
Median stiffness-profile error (relative L2) over 5 random sensor draws, 2% noise unless stated:

| Sensors | Profile error | Taper error |
|---|---|---|
| 10 deflection, 0% noise | 0.048 | 16% |
| 10 deflection, 1% noise | 0.105 | 34% |
| 10 deflection, 2% noise | 0.103 | 32% |
| 10 deflection, 5% noise | 0.074 | 24% |
| 10 deflection + 3 strain gauges | 0.063 | 18% |
| 10 deflection + 5 strain gauges | 0.033 | 7% |

With deflection sensors only, the result changed by a factor of 2 to 3 when the starting guess was changed (profile errors 0.19 to 0.27), and was not
monotone in noise. Both are signs that the optimiser path, not the data, decides the answer.

## Why identification is hard (classical benchmark, no neural network)
- EI0 and taper are almost perfectly entangled in deflection data (correlation 0.995; the uncertainty on the taper is about 95% of its value).
- The outer third of the span supplies only about 1% of the tip deflection, because the bending moment vanishes there.
- A classical least-squares fit with exact physics reaches a similar error (median 0.13 at 2% noise), so the limit comes from the sensors, not the network.
- Adding strain gauges (which measure the curvature M/EI directly) reduces the median classical error from 0.13 to 0.056 (3 gauges), 0.042 (5) and 0.033 (10).

## Take-away
Deflection sensors alone cannot pin down a tapered stiffness profile. A second sensor type (strain gauges) makes identification reliable.

## Limits
Simulated data only, a one-dimensional nondimensional beam, and a known load.
