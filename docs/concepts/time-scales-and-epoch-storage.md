# Time Scales and Epoch Storage

In astrodynamics, a single physical instant may be expressed in several astronomical time scales: Terrestrial Time
(TT), International Atomic Time (TAI), Coordinated Universal Time (UTC), Universal Time 1 (UT1), mixed UT, and
Barycentric Dynamical Time (TDB).[^kaplan][^sofa] DiffOrb adopts TT as the canonical reference scale for general
observation epochs and TDB as the canonical independent variable for dynamical states and planetary ephemerides.

## Canonical Time-Scale Conventions

A single physical epoch can be transformed among all supported time scales without altering the underlying instant.
DiffOrb separates terrestrial timekeeping from Solar System dynamics. Terrestrial Time (TT) serves as the canonical
scale for observation epochs and Earth-rotation transformations. In contrast, Barycentric Dynamical Time (TDB) serves
as the canonical independent variable for orbital propagation, planetary ephemerides, and celestial reference-frame
transformations.[^kaplan]

## Two-Part Julian Dates

To preserve numerical precision, epochs are represented as two-part Julian dates,
\(\mathrm{JD} = \mathrm{JD}_1 + \mathrm{JD}_2\), following the Standards of Fundamental Astronomy (SOFA)
convention.[^sofa] In this representation, \(\mathrm{JD}_1\) holds the integer or half-integer epoch day, and
\(\mathrm{JD}_2\) holds the fractional day or small time offset. Retaining both components throughout all time-scale
transformations prevents roundoff loss during the addition of small offsets or relativistic scale corrections. Both
components should be preserved in double-precision arithmetic rather than summed into a single scalar Julian date.

## Astronomical Time Scales

In the International Astronomical Union (IAU) framework, astronomical time scales divide into uniform atomic or
relativistic coordinate scales and scales tied to Earth's actual rotation.[^kaplan] DiffOrb implements TAI, TT, UTC,
UT1, mixed UT, and TDB. Geocentric Coordinate Time (TCG) and Barycentric Coordinate Time (TCB) form the formal
relativistic foundation of the IAU system. However, they are not included among the operational time scales in DiffOrb.

### Terrestrial Time

TT is an idealized uniform time scale on the rotating geoid and serves as the canonical reference scale for epoch
transformations. It is realized from International Atomic Time through the exact relation
\(\mathrm{TT} = \mathrm{TAI} + 32.184\,\mathrm{s}\).[^sofa] Transformations involving civil UTC, Earth-rotation UT1,
and barycentric TDB are all referenced to TT.

### International Atomic Time

TAI is a continuous, uniform atomic time scale without leap seconds. It serves as the intermediate scale linking UTC
and TT.

### Coordinated Universal Time

UTC is the civil broadcast time scale. In DiffOrb, UTC is defined only for epochs on or after 1962 January 1. Earlier
epochs are represented in UT1.

Although early forms of UTC were introduced in 1961, DiffOrb adopts 1962 January 1 as the boundary epoch. High-precision
Earth Orientation Parameter (EOP) series begin on that date. This boundary also matches the JPL Horizons convention,
which interprets observer-table UT as UT1 prior to 1962 January 1 and as UTC from that date onward.[^horizons-ut]

Prior to 1972, UTC employed linear frequency offsets and fractional step adjustments rather than integer leap seconds.
DiffOrb retains this historical definition. Therefore, converted observation epochs from 1962 through 1971 preserve
their true civil definition.

### Universal Time 1 and Mixed UT

UT1 is directly proportional to the Earth Rotation Angle and is the time scale required for terrestrial-to-celestial
coordinate transformations.[^kaplan][^iers]

DiffOrb transforms between TT and UT1 using observed EOP data from the first tabulated epoch onward. Earlier epochs
rely on the historical \(\Delta T = \mathrm{TT} - \mathrm{UT1}\) model of Morrison et al. (2021).[^morrison]

DiffOrb also supports a mixed UT convention, representing UT1 before 1962 January 1 and UTC on and after that date.

### Barycentric Dynamical Time

TDB is the barycentric dynamical time scale used as the independent argument of planetary ephemerides and equations of
motion. Unlike TCB, TDB is linearly scaled to match the long-term average rate of TT at the geocenter, and it differs
from TT primarily by periodic relativistic terms.[^kaplan]

DiffOrb evaluates \(\mathrm{TDB} - \mathrm{TT}\) using the analytical series adopted by SOFA (Fairhead & Bretagnon
1990).[^sofa] The inverse transformation from TDB to TT is obtained by fixed-point iteration of the forward series.

In the topocentric formulation, \(\mathrm{TDB} - \mathrm{TT}\) includes a small diurnal relativistic term that depends on
the observer's International Terrestrial Reference System (ITRS) coordinates. If no terrestrial location is specified,
DiffOrb evaluates the geocentric value.

## Separation of TT and TDB

Terrestrial timekeeping (UTC, UT1, and EOP) and Solar System dynamics have distinct physical roles. Terrestrial Time
provides a uniform terrestrial scale that bridges civil time, Earth-rotation measurements, and barycentric
transformations. In contrast, Solar System equations of motion and planetary ephemerides are formulated in Barycentric
Dynamical Time. Therefore, DiffOrb represents general observation epochs in TT and dynamical state epochs in TDB.

## See Also

- [Frames and State Representation](frames-and-state-representation.md): TDB epochs paired with Cartesian states.
- [Earth Rotation and Orientation Parameters](earth-rotation-and-orientation-parameters.md): role of TT, UT1, and EOP
  in terrestrial-to-celestial transformations.
- [Earth Orientation Data (EOP)](../guides/configure-earth-orientation-data.md) and
  [Time Objects and Scales](../guides/work-with-time-objects-and-scales.md): practical EOP and time-scale examples.

## References

[^kaplan]: Kaplan, G. H. (2005). *The IAU Resolutions on Astronomical Reference Systems, Time Scales, and Earth Rotation Models: Explanation and Implementation*, U.S. Naval Observatory Circular 179, especially the sections on TT, TDB, UTC, and UT1. <https://aa.usno.navy.mil/publications/Circular_179>
[^sofa]: Standards of Fundamental Astronomy. *SOFA Tools for Earth Attitude* and *SOFA Time Scale and Calendar Tools*, including the two-part Julian date convention and the analytical TDB-TT series. <https://www.iausofa.org/>
[^iers]: International Earth Rotation and Reference Systems Service. *IERS Conventions (2010)*, especially the sections on UT1, Earth rotation, and Earth orientation parameters.
[^horizons-ut]: JPL Solar System Dynamics. *Horizons System Manual*, quantity 30, "TDB-UT," which defines observer-table UT as UT1 before 1962 and UTC from 1962 onward. <https://ssd.jpl.nasa.gov/horizons/manual.html>
[^morrison]: Morrison, L. V., Stephenson, F. R., Hohenkerk, C. Y., & Zawilski, M. (2021). *Addendum 2020 to 'Measurement of the Earth's rotation: 720 BC to AD 2015'*. Proceedings of the Royal Society A, 477(2246), 20200776. <https://doi.org/10.1098/rspa.2020.0776>
