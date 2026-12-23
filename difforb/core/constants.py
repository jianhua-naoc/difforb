from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp

from difforb.core.d64 import Double64

jax.config.update('jax_enable_x64', True)

ARCSEC_TO_DEG = jnp.array(1. / 3600., dtype=jnp.float64)
DEG_TO_ARCSEC = jnp.array(3600., dtype=jnp.float64)
RAD_TO_ARCSEC = jnp.array(1. / jnp.pi * 180 * 3600., dtype=jnp.float64)

J2000 = jnp.array(2451545.0, dtype=jnp.float64)
DAY_S = jnp.array(86400.0, dtype=jnp.float64)
JULIAN_CENTURY = jnp.array(36525.0, dtype=jnp.float64)
MJD_START = jnp.array(2400000.5, dtype=jnp.float64)
LC = jnp.array(1.48082686741e-8, dtype=jnp.float64)

# Ref: NASA JPL Horizon (from IAU 2015)
R_SUN = jnp.array(0.004650467260962157, dtype=jnp.float64)  # AU, solar radius

# Ref: DE441 tech comments
AU_M = jnp.array(149597870700.0, dtype=jnp.float64)
AU_KM = jnp.array(149597870.7, dtype=jnp.float64)
INV_AU_KM = jnp.reciprocal(AU_KM)
C_KM_SEC = jnp.array(2.9979245800000000e5, dtype=jnp.float64)
C = C_KM_SEC / AU_KM * DAY_S  # AU/DAY
INV_C = jnp.reciprocal(C)
INV_C2 = jnp.reciprocal(C * C)
J2_SUN = jnp.array(2.1961391516529825e-7, dtype=jnp.float64)
# AU^3/DAY^2
GM_SUN = jnp.array(2.9591220828411951e-04, dtype=jnp.float64)


# Exact 106-bit double-double constants derived from exact IAU definitions.
with localcontext() as _ctx:
    _ctx.prec = 60
    _J2000_DEC = Decimal("2451545")
    _DAY_S_DEC = Decimal("86400")
    _AU_M_DEC = Decimal("149597870700")
    _AU_KM_DEC = _AU_M_DEC / Decimal("1000")
    _C_KM_SEC_DEC = Decimal("299792.458")
    _C_DEC = _C_KM_SEC_DEC * _DAY_S_DEC / _AU_KM_DEC
    _INV_C_DEC = Decimal(1) / _C_DEC
    _INV_C2_DEC = _INV_C_DEC * _INV_C_DEC

    J2000_D64 = Double64.from_decimal(_J2000_DEC)
    DAY_S_D64 = Double64.from_decimal(_DAY_S_DEC)
    AU_M_D64 = Double64.from_decimal(_AU_M_DEC)
    AU_KM_D64 = Double64.from_decimal(_AU_KM_DEC)
    # Precomputed reciprocal avoids Double64 division during km -> au conversion.
    INV_AU_KM_D64 = Double64.from_decimal(Decimal(1) / _AU_KM_DEC)
    C_KM_SEC_D64 = Double64.from_decimal(_C_KM_SEC_DEC)
    C_D64 = Double64.from_decimal(_C_DEC)
    INV_C_D64 = Double64.from_decimal(_INV_C_DEC)
    INV_C2_D64 = Double64.from_decimal(_INV_C2_DEC)
