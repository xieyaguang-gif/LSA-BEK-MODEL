"""Unified BEK, inertial, and disk-frame nondimensional scaling helpers.

All conversions derive analytically from the BEK Rossby number ``Ro``:
    d = Omega_d / Omega_BEK = (2 - Ro - Ro^2) / 2
    f = Omega_f / Omega_BEK = d + Ro = (2 + Ro - Ro^2) / 2
    Co = 2 - Ro - Ro^2 = 2 * d

Conventions
-----------
- Local Reynolds number: ``Re = abs(Ro) * R``, where ``R = r* / delta_BEK``
  and ``delta_BEK = sqrt(nu / Omega_BEK)``.
- Disk viscous length: ``delta_d = sqrt(nu / Omega_d) = delta_BEK / sqrt(d)``,
  so ``r_disk = r* / delta_d = R * sqrt(d)`` and ``R = r_disk / sqrt(d)``.
- Inertial frequencies: ``omega* = omega_BEK * Omega_BEK = omega_disk * Omega_d``,
  so ``omega_disk = omega_BEK / d``.
- Local azimuthal wavenumber: ``k_theta = beta / R = beta * abs(Ro) / Re``.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Scaling:
    """Analytic scaling relations for a rotating-disk BEK boundary layer."""
    ro: float

    def __post_init__(self):
        if not np.isfinite(self.ro) or not -1.0 <= self.ro <= 1.0:
            raise ValueError("BEK Rossby number requires finite -1 <= ro <= 1")
        object.__setattr__(self, "ro", float(self.ro))

    @property
    def disk_rotation(self) -> float:
        """Omega_disk / Omega_BEK = (2 - Ro - Ro^2) / 2."""
        return (2.0 - self.ro - self.ro * self.ro) / 2.0

    @property
    def external_rotation(self) -> float:
        """Omega_external / Omega_BEK = disk_rotation + Ro."""
        return self.disk_rotation + self.ro

    @property
    def coriolis(self) -> float:
        """BEK Coriolis parameter Co = 2 - Ro - Ro^2."""
        return 2.0 - self.ro - self.ro * self.ro

    def _require_nonzero_ro(self) -> None:
        if self.ro == 0.0:
            raise ValueError("Re/R conversion requires nonzero Ro (differential rotation)")

    def _require_rotating_disk(self) -> None:
        if self.disk_rotation == 0.0:
            raise ValueError("Disk-frame normalization is undefined at Ro=1 (stationary disk)")

    def radius_to_re(self, radius):
        """Convert BEK radius R = r*/delta_BEK to Re = abs(Ro)*R."""
        return abs(self.ro) * np.asarray(radius, dtype=float) if np.ndim(radius) else abs(self.ro) * float(radius)

    def re_to_radius(self, re):
        """Convert Re = abs(Ro)*R to BEK radius R = r*/delta_BEK."""
        self._require_nonzero_ro()
        return np.asarray(re, dtype=float) / abs(self.ro) if np.ndim(re) else float(re) / abs(self.ro)

    def bek_to_disk_length(self, length):
        """Convert BEK length (units delta_BEK) to disk length (units delta_d)."""
        factor = math.sqrt(self.disk_rotation)
        return np.asarray(length, dtype=float) * factor if np.ndim(length) else float(length) * factor

    def disk_to_bek_length(self, length):
        """Convert disk length (units delta_d) to BEK length (units delta_BEK)."""
        self._require_rotating_disk()
        factor = 1.0 / math.sqrt(self.disk_rotation)
        return np.asarray(length, dtype=float) * factor if np.ndim(length) else float(length) * factor

    def disk_radius_to_re(self, r_disk):
        """Convert disk-scaled radius r*/delta_d directly to BEK Re = abs(Ro)*R."""
        return self.radius_to_re(self.disk_to_bek_length(r_disk))

    def re_to_disk_radius(self, re):
        """Convert BEK Re = abs(Ro)*R directly to disk-scaled radius r*/delta_d."""
        return self.bek_to_disk_length(self.re_to_radius(re))

    def bek_to_disk_frequency(self, omega_bek):
        """Convert frequency from Omega_BEK units to Omega_disk units."""
        self._require_rotating_disk()
        inv_d = 1.0 / self.disk_rotation
        return omega_bek * inv_d

    def disk_to_bek_frequency(self, omega_disk):
        """Convert frequency from Omega_disk units to Omega_BEK units."""
        return omega_disk * self.disk_rotation

    def bek_to_disk_velocity(self, vel_bek):
        """Convert physical velocity from sqrt(nu*Omega_BEK) to sqrt(nu*Omega_d) units."""
        self._require_rotating_disk()
        return vel_bek / math.sqrt(self.disk_rotation)

    def disk_to_bek_velocity(self, vel_disk):
        """Convert physical velocity from sqrt(nu*Omega_d) to sqrt(nu*Omega_BEK) units."""
        return vel_disk * math.sqrt(self.disk_rotation)

    def disk_to_bek_rscaled_velocity(self, vel_over_r_omega_d):
        """Convert velocity normalized by (r* Omega_d) to (r* Omega_BEK) units."""
        return vel_over_r_omega_d * self.disk_rotation

    def bek_to_disk_rscaled_velocity(self, vel_over_r_omega_bek):
        """Convert velocity normalized by (r* Omega_BEK) to (r* Omega_d) units."""
        self._require_rotating_disk()
        return vel_over_r_omega_bek / self.disk_rotation

    def stationary_omega_bek(self, beta: float) -> float:
        """Inertial frequency (Omega_BEK units) of a disk-stationary wave of mode beta."""
        return float(beta) * self.disk_rotation

    def local_azimuthal_wavenumber(self, beta: float, re: float) -> float:
        """Local azimuthal wavenumber k = beta * abs(Ro) / Re = beta / R."""
        self._require_nonzero_ro()
        if not np.isfinite(re) or re <= 0:
            raise ValueError("re must be positive and finite")
        return float(beta) * abs(self.ro) / float(re)

    def as_dict(self) -> dict:
        """Serialize scaling ratios for JSON provenance metadata."""
        d = self.disk_rotation
        return dict(
            ro=self.ro,
            coriolis=self.coriolis,
            disk_rotation=d,
            external_rotation=self.external_rotation,
            length_disk_to_bek=None if d == 0.0 else 1.0 / math.sqrt(d),
            frequency_bek_to_disk=None if d == 0.0 else 1.0 / d,
        )
