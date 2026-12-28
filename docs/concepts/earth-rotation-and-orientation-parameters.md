# Earth Rotation and Orientation Parameters

The Earth-rotation model in DiffOrb transforms terrestrial site coordinates defined in the International Terrestrial
Reference System (ITRS) into geocentric position and velocity vectors in the Geocentric Celestial Reference System
(GCRS). DiffOrb adopts the modern International Astronomical Union (IAU) Celestial Intermediate Origin (CIO)-based
formulation, computes the auxiliary quantities required for the classical equinox-based formulation, and incorporates
observed Earth Orientation Parameters (EOP) from the International Earth Rotation and Reference Systems Service
(IERS).[^iau][^kaplan][^iers]

## Two IAU Transformation Formulations

The modern IAU framework provides 2 mathematically equivalent formulations of the ITRS-to-GCRS
transformation.[^iau][^kaplan]

![Two equivalent ITRS to GCRS transformation paths](../assets/concepts/earth-rotation-model-paths.svg)

*Transformation paths, after Kaplan (2005), p. 56.[^kaplan]*

In the classical equinox-based formulation, the transformation consists of 3 sequential rotations:

1. ITRS to Terrestrial Intermediate Reference System (TIRS) by polar motion.
2. TIRS to the true equator and equinox of date by Greenwich apparent sidereal time.
3. True equator and equinox of date to GCRS by the equinox-based nutation, precession, and frame-bias
   rotation.[^kaplan][^urban]

In the modern CIO-based formulation, the transformation consists of 3 sequential rotations:

1. ITRS to TIRS by polar motion.
2. TIRS to Celestial Intermediate Reference System (CIRS) by the Earth Rotation Angle (ERA).
3. CIRS to GCRS by the CIO-based nutation, precession, and frame-bias rotation.[^kaplan][^urban]

In the CIO-based convention, Earth rotation is represented by the angle between the CIO and the Terrestrial
Intermediate Origin (TIO) measured along the equator of the Celestial Intermediate Pole (CIP). Both formulations
represent the same physical transformation and differ only in the intermediate reference axes used to decompose the
rotation matrix.[^iau][^kaplan]

Both formulations depend on the same fundamental arguments: Terrestrial Time (TT) for the precession-nutation and
frame-bias model, Universal Time 1 (UT1) for Earth's instantaneous rotation angle, and observed EOP series for polar
motion and celestial-pole offsets.[^kaplan][^iers]

## Advantages of the CIO-Based Formulation

DiffOrb adopts the CIO-based formulation as its operational ITRS-to-GCRS transformation. Its primary advantage is the
explicit separation of the transformation into 3 independent physical components:[^kaplan][^sofa]

- Polar motion.
- Axial Earth rotation.
- Nutation, precession, and frame bias.

In the equinox-based formulation, Greenwich apparent sidereal time couples Earth rotation with precession and nutation
through the equation of the equinoxes. In contrast, the Earth Rotation Angle (ERA) in the CIO-based formulation is a
direct linear function of UT1. Axial spin is therefore separated completely from the celestial motion of the
pole.[^iau][^kaplan]

DiffOrb also computes the auxiliary quantities of the equinox-based formulation, including Greenwich sidereal time and
the equation of the equinoxes, to maintain compatibility with classical references and permit direct comparison between
the 2 formulations.

## Short-Term and Long-Term Precession-Nutation Models

DiffOrb employs 2 models for the precession-nutation and frame-bias component of Earth rotation.

From 1799 January 1 through 2202 January 1, DiffOrb applies the IAU 2006/2000A precession-nutation model together with
observed EOP celestial-pole offsets. Within this interval, the CIP coordinates, the CIO locator \(s\), the
precession-bias quantities, and the nutation series follow the standard IAU formulation.

Outside that interval, DiffOrb adopts the long-term precession model of Vondrák, Capitaine, & Wallace (2011) rather
than extrapolating the short-term series beyond its range of validity. This long-term model supplies the mean
obliquity, the CIP coordinates, the CIO locator \(s\), and the precession angles for historical and far-future
epochs.[^vondrak]

## Earth Orientation Parameters

Earth's actual rotation is not fully described by a uniform spin rate or by analytical precession-nutation models
alone. Unmodeled geophysical excitations and Free Core Nutation (FCN) introduce small empirical variations relative to
the analytical models.[^kaplan][^iers] Observed daily EOP series therefore serve 3 roles in DiffOrb:[^iers-c04]

- Relating civil time (UTC) to UT1 through observed \(\mathrm{UT1} - \mathrm{UTC}\) offsets for modern epochs.
- Supplying polar-motion coordinates (\(x_p, y_p\)) for the ITRS-to-TIRS transformation.
- Supplying observed celestial-pole offsets (\(\delta\Delta\psi, \delta\Delta\varepsilon\)) that are added to the
  modeled nutation in longitude and obliquity prior to forming the CIP unit vector and the CIRS-to-GCRS matrix.

DiffOrb adopts the IERS EOP 20 C04 series (0h UTC, \(\delta\Delta\psi / \delta\Delta\varepsilon\), 1962 to present) as
its standard reference dataset.[^iers-c04] Accordingly, UTC is defined only from 1962 January 1 onward, while earlier
epochs are represented in UT1 or mixed UT.

For epochs outside the tabulated EOP span, DiffOrb applies an explicit boundary convention to polar motion and
celestial-pole offsets. Prior to the first tabulated epoch, polar-motion coordinates and celestial-pole offsets are set
to zero. After the final tabulated epoch, these quantities are held constant at their last observed values rather than
extrapolated. Since geophysical variations cannot be predicted reliably far ahead, EOP tables should be kept current
for recent ground-based optical astrometry and planetary radar reductions. In contrast, space-based observations whose
observer states are already specified in BCRS or GCRS do not require EOP data for observer geometry.

## See Also

- [Time Scales and Epoch Storage](time-scales-and-epoch-storage.md): TT, UTC, UT1, and TDB definitions.
- [Frames and State Representation](frames-and-state-representation.md): celestial reference-frame transformations.
- [Earth Orientation Data (EOP)](../guides/configure-earth-orientation-data.md),
  [Earth Rotation Matrices](../guides/get-earth-rotation-quantities-and-matrices.md), and
  [Ground and Space Sites](../guides/create-ground-and-space-sites.md): practical EOP, matrix, and site examples.

## References

[^iau]: International Astronomical Union. Resolutions adopted at the XXIVth and XXVIth General Assemblies, especially Resolution B1.8 of 2000 and the 2006 precession resolutions. <https://www.iau.org/Iau/Iau/Publications/List-of-Resolutions.aspx>
[^kaplan]: Kaplan, G. H. (2005). *The IAU Resolutions on Astronomical Reference Systems, Time Scales, and Earth Rotation Models: Explanation and Implementation*, U.S. Naval Observatory Circular 179, especially Chapters 5 and 6. <https://aa.usno.navy.mil/publications/Circular_179>
[^urban]: Urban, S. E., & Seidelmann, P. K. (eds.). *Explanatory Supplement to the Astronomical Almanac*, especially the ITRS-to-GCRS transformation sections.
[^iers]: International Earth Rotation and Reference Systems Service. *IERS Conventions (2010)*, Chapter 5, "Transformation between the International Terrestrial Reference System and the Geocentric Celestial Reference System." <https://www.iers.org/IERS/EN/Publications/TechnicalNotes/tn36>
[^sofa]: Standards of Fundamental Astronomy. Earth-rotation and reference-system routines implementing the modern CIO/CIP formulation. <https://www.iausofa.org/>
[^vondrak]: Vondrák, J., Capitaine, N., & Wallace, P. T. (2011). *New precession expressions, valid for long time intervals*. Astronomy & Astrophysics, 534, A22. <https://doi.org/10.1051/0004-6361/201117274>
[^iers-c04]: International Earth Rotation and Reference Systems Service. *EOP 20 C04 (IAU 2000A, dPsi, dEps), 0h UTC, 1962-now*. <https://datacenter.iers.org/versionMetadata.php?filename=latestVersionMeta%2F236_EOP_C04_20_dPsi_dEps_62-NOW_IAU2000236.txt>
