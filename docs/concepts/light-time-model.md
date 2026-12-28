# Light-Time Model

Both optical and radar observation models require an iterative light-time correction. Due to the finite speed of light,
the target state must be evaluated at the retarded emission or bounce epoch rather than at the receive epoch.

## Optical One-Way Light Time

Optical observations require a one-way light-time solution. The reported observation epoch corresponds to the receive
epoch \(t_{\mathrm{r}}\). The observer state is evaluated at \(t_{\mathrm{r}}\), and the target state is evaluated at
the retarded emission epoch \(t_{\mathrm{e}} = t_{\mathrm{r}} - \tau_{\mathrm{opt}}\). The vector
\(\boldsymbol{r}_{\mathrm{body}}(t_{\mathrm{r}} - \tau_{\mathrm{opt}}) - \boldsymbol{r}_{\mathrm{obs}}(t_{\mathrm{r}})\)
defines the light-time-corrected geometric direction from the observer to the target.

![One-way optical light-time geometry from the target emission epoch to the observer receive epoch](../assets/concepts/optical-one-way-light-time-geometry.png){ width="560" style="display: block; margin: 1rem auto 0;" }

The one-way light time \(\tau_{\mathrm{opt}}\) satisfies:

\[
\tau_{\mathrm{opt}} =
\frac{1}{c}
\left\|
\boldsymbol{r}_{\mathrm{body}}(t_{\mathrm{r}} - \tau_{\mathrm{opt}})
-
\boldsymbol{r}_{\mathrm{obs}}(t_{\mathrm{r}})
\right\|
+ \Delta\tau_{\mathrm{rel}}.
\]

Here \(c\) is the speed of light, \(\boldsymbol{r}_{\mathrm{body}}\) is the barycentric target position, and
\(\boldsymbol{r}_{\mathrm{obs}}\) is the barycentric observer position. The term \(\Delta\tau_{\mathrm{rel}}\) is the
relativistic Shapiro delay produced by gravitating bodies.[^shapiro]

Evaluating the one-way light-time equation requires continuous interpolation of the target trajectory, the observer
state at \(t_{\mathrm{r}}\), and transformation of the observation epoch to Barycentric Dynamical Time (TDB).

## Radar Two-Way Light Time

Radar observations require a two-way light-time solution consisting of an up-leg from the transmitter to the target and
a down-leg from the target to the receiver.[^yeomans] DiffOrb supports either the receive epoch or the transmit epoch
as the specified reference epoch of the observation.

If the receive epoch \(t_{\mathrm{r}}\) is specified as the reference epoch, the signal path is solved backward in
time from reception.

![Two-way radar light-time geometry showing the transmit, bounce, and receive epochs](../assets/concepts/radar-two-way-light-time-geometry.png){ width="560" style="display: block; margin: 1rem auto 0;" }

The down-leg light time \(\tau_{\mathrm{d}}\) satisfies:

\[
\tau_{\mathrm{d}} =
\frac{1}{c}
\left\|
\boldsymbol{r}_{\mathrm{body}}(t_{\mathrm{r}} - \tau_{\mathrm{d}})
-
\boldsymbol{r}_{\mathrm{rx}}(t_{\mathrm{r}})
\right\|
+ \Delta\tau_{\mathrm{d,rel}}
+ \Delta\tau_{\mathrm{d,cor}}
+ \Delta\tau_{\mathrm{d,tropo}}.
\]

This defines the bounce epoch at the target:

\[
t_{\mathrm{b}} = t_{\mathrm{r}} - \tau_{\mathrm{d}}.
\]

The up-leg light time \(\tau_{\mathrm{u}}\) then satisfies:

\[
\tau_{\mathrm{u}} =
\frac{1}{c}
\left\|
\boldsymbol{r}_{\mathrm{body}}(t_{\mathrm{b}})
-
\boldsymbol{r}_{\mathrm{tx}}(t_{\mathrm{b}} - \tau_{\mathrm{u}})
\right\|
+ \Delta\tau_{\mathrm{u,rel}}
+ \Delta\tau_{\mathrm{u,cor}}
+ \Delta\tau_{\mathrm{u,tropo}}.
\]

The first subscript on each propagation-delay term identifies the signal leg, with \(\mathrm{d}\) denoting the down-leg
and \(\mathrm{u}\) denoting the up-leg. The \(\Delta\tau_{\mathrm{d,rel}}\) and \(\Delta\tau_{\mathrm{u,rel}}\)
terms represent relativistic Shapiro delays.[^shapiro] The \(\Delta\tau_{\mathrm{d,cor}}\) and
\(\Delta\tau_{\mathrm{u,cor}}\) terms represent solar-corona plasma delays.[^muhleman-anderson] The
\(\Delta\tau_{\mathrm{d,tropo}}\) and \(\Delta\tau_{\mathrm{u,tropo}}\) terms represent Earth tropospheric
delays.[^urban]

If the transmit epoch \(t_{\mathrm{tx}}\) is specified as the reference epoch, the 2 legs are solved forward in
time. The bounce epoch is determined from the transmitter-to-target up-leg, and the receive epoch is subsequently
determined from the target-to-receiver down-leg.

The transmitter and receiver may be the same antenna for monostatic radar or distinct antennas for bistatic radar. The
modeled radar delay is the converged round-trip light time.

## Radar Doppler Reduction

Radar Doppler reduction uses the same converged two-way light-time model as radar delay. Classical formulations derive
the Doppler shift from analytical expressions for the time derivatives of the up-leg and down-leg path
lengths.[^yeomans]

In DiffOrb, the radar Doppler shift is formulated directly as the time derivative of the converged round-trip light
time with respect to the radar reference epoch. Consequently, radar delay and radar Doppler shift observables remain
strictly consistent with the same signal-path and propagation-delay model.

## See Also

- [Numerical Integrators and Dense Trajectories](numerical-integrators-and-dense-trajectories.md): dense trajectory
  interpolation during light-time iteration.
- [Ephemeris Products](ephemeris-products.md): geometric, astrometric, and apparent reduction levels.
- [Ground and Space Sites](../guides/create-ground-and-space-sites.md) and
  [Planetary Radar Ephemerides](../guides/get-radar-outputs-in-monostatic-and-bistatic-geometry.md): practical site and
  radar examples.

## References

[^shapiro]: Shapiro, I. I. (1964). *Fourth Test of General Relativity*. Physical Review Letters, 13(26), 789-791.
<https://doi.org/10.1103/PhysRevLett.13.789>
[^yeomans]: Yeomans, D. K., Campbell, D. B., Chodas, P. W., Giorgini, J. D., & Ostro, S. J. (1992). *Asteroid and
Comet Orbits Using Radar Data*. The Astronomical Journal, 103(1), 303-317.
[^muhleman-anderson]: Muhleman, D. O., & Anderson, J. D. (1981). *Solar wind electron densities from Viking
dual-frequency radio measurements*. The Astrophysical Journal, 247, 1093-1101. NASA NTRS record:
<https://ntrs.nasa.gov/citations/19810061604>
[^urban]: Urban, S. E., & Seidelmann, P. K. (eds.). *Explanatory Supplement to the Astronomical Almanac*, especially
Section 8.7.7 on tropospheric delay.
