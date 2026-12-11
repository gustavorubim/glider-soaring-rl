# Are the simulated thermals realistic?

Short answer: the realistic ("boss") sky matches the Allen (2006) updraft model for a deep summer
boundary layer (zi about 2 to 2.5 km), and its 150 m radius is a sensible size for a thermal a glider
can circle in. On a shallower day (zi 1 to 1.5 km) real updrafts are narrower and more numerous, and
the number of *strong* thermals per km² is lower than the total. The defaults are kept; the test
sweep's density and width buckets already cover the harder end.

![Allen and Lenschow-Stephens thermal size and density against the simulator](media/realism/allen_vs_sim.png)

## What the simulator uses

| Sky | Median radius | Density | Strength |
|---|---|---|---|
| Boss (held-out test, `BOSS`) | 150 m (lognormal, sigma 0.4) | 1.5 to 2.5 per km² | lognormal around 1.2 m/s, clipped 0.2 to 2.4 m/s; about 30% above 1.5 m/s |
| Curriculum (`CURRICULUM`) | 150 to 450 m | 0.1 to 0.7 thermals met per km flown | same |
| Earlier WeGlide-fitted sky | 450 m | 0.25 to 0.7 per km² | same |

## Published numbers

**Allen (2006).** Updraft outer radius r2 = max(10, 0.102 (z/zi)^(1/3) (1 - 0.25 z/zi) zi) (his
Eq. 12), so the diameter D = 2 r2 is about 0.13 to 0.15 zi in mid-layer. The number of updrafts in an
area A is N = 0.6 A / (zi r2) (Eq. 20), i.e. 1.2 / (zi D) per unit area, from Lenschow and Stephens'
finding that a straight line meets about 1.2 thermals per zi of length above z = 0.2 zi.

| zi | z / zi | Allen radius | Allen density |
|---|---|---|---|
| 1.0 km | 0.3 / 0.5 / 0.7 | 63 / 71 / 75 m | 9.5 / 8.5 / 8.0 per km² |
| 1.5 km | 0.3 / 0.5 / 0.7 | 95 / 106 / 112 m | 4.2 / 3.8 / 3.6 per km² |
| 2.0 km | 0.3 / 0.5 / 0.7 | 126 / 142 / 149 m | 2.4 / 2.1 / 2.0 per km² |
| 2.5 km | 0.3 / 0.5 / 0.7 | 158 / 177 / 187 m | 1.5 / 1.4 / 1.3 per km² |

**Lenschow and Stephens (1980)**, aircraft measurements over the ocean: mean thermal diameter about
0.16 (z/zi)^(1/3) (1 - 0.25 z/zi) zi, about 20% smaller than Allen's, and about 1.2 thermals per zi
of flight line. Both count every updraft, most of them weak: Allen's mean updraft speed at mid-layer
is about 0.36 w*, roughly 0.7 m/s for w* = 2 m/s.

**Konovalov (1970)**, thermals marked by gliders at 300 to 1500 m: widths from about 250 m to over
1.6 km (features under 150 m were not counted). These are the usable thermals a pilot circles in,
which are larger than the mean updraft.

**Convective cell spacing.** Vertical-velocity spectra peak at a wavelength of about 1.5 zi (Kaimal
et al. 1976, Young 1987), and roll and cloud-street spacing is about 2 to 6 zi. For zi = 1.5 to
2.5 km that puts good thermals about 2 to 4 km apart, wider than the boss sky's all-updraft spacing.

## Verdict

- **Radius.** 150 m is realistic for a usable thermal: about 1.5 times Allen's mean updraft at
  zi = 1.5 km and equal to it at zi = 2 to 2.5 km. A glider circles at 60 to 100 m radius, so it needs a
  core of about 100 m or more; the `width_100m` bucket is a hard but real case.
- **Density.** 1.5 to 2.5 per km² matches Allen for zi = 2 to 2.5 km, counting all updrafts. Only about
  30% of the simulated thermals exceed 1.5 m/s, so strong thermals are about 0.5 to 0.8 per km², roughly
  1.1 to 1.4 km apart: on the generous side of the 2 to 4 km cell spacing. The `dens_1` and `dens_0.5`
  buckets are closer to an average day for good thermals; the boss sky is a good day.
- **Kept as is.** Changing the boss sky would make every earlier number incomparable. The density and
  width buckets of the condition sweep already measure the harder, still realistic, end, and the
  overnight work trains on them.

## Not verified

The often-quoted 2.5 zi thermal spacing, updraft area fractions of 0.2 to 0.4, and Reichmann's,
Gedeon's and Childress's figures could not be checked against the original texts. Young (1988) and
Williams and Hacker (1992) were paywalled. The thermal table in this repo's WeGlide database could give
the distance between successive climbs directly; its fitted radius is the glider's turn radius, not
the thermal's size.

## Sources

- M. J. Allen, *Updraft Model for Development of Autonomous Soaring Uninhabited Air Vehicles*,
  NASA/TM-2006-214382 and AIAA 2006-1510. https://ntrs.nasa.gov/citations/20060004052
- D. H. Lenschow and P. L. Stephens, The role of thermals in the convective boundary layer,
  *Boundary-Layer Meteorology* 19, 509 to 532 (1980). doi:10.1007/BF00122351
- S. Ganapathi Raju, E. Poquillon, E. Rachelson, *A Survey on Thermal Updraft Models*, ISAE-SUPAERO
  (restates Lenschow-Stephens' coefficients). https://websites.isae-supaero.fr/IMG/pdf/report.pdf
- D. A. Konovalov, On the structure of thermals, XII OSTIV Congress (1970); *Technical Soaring* 29(4), 2005.
- J. C. Kaimal et al., Turbulence structure in the convective boundary layer, *J. Atmos. Sci.* 33,
  2152 to 2169 (1976); G. S. Young, *J. Atmos. Sci.* (1987, 1988).
- R. Stull, UBC ATSC 113 soaring notes (a thermal plume is about as wide as zi is deep).
