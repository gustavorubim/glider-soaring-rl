# Can a small weather model say where thermals will be?

**Short answer: only if it starts from a 1 to 2 km picture of the moving air itself, and then for
about 20 to 35 minutes.** The land pattern and the day's forecast say little about exact positions.
Data a glider can download today does not contain that 1 km picture.

![Forecast skill against lead time](predictability.png)

## Test

We ran our large-eddy model (100 m cells, 20 km square, 64 levels) for an hour on three forecast days
(illinois 2023-10-01, florida 2024-10-22 and florida 2024-02-10). We then copied each sky, disturbed the copy and ran both for
another hour. Each 1 km square was compared at mid depth. Results are averages over the three days.

| Start of the copy | Minutes until correlation falls below 0.5 | Correlation at 20 min | Best lift found at 20 min |
| --- | ---: | ---: | ---: |
| Perfect, plus tiny noise | over 60 | 1.00 | 0.97 |
| Perfect, 15% heat and 1 m/s wind error, drift corrected | 54 | 0.92 | 0.52 |
| The same without drift correction | 10 | -0.11 | -0.07 |
| Air known at 1 km | 36 | 0.75 | 0.33 |
| Air known at 2 km | 20 | 0.47 | 0.38 |
| Air known at 4 km | never above | 0.21 | 0.27 |
| No model: old picture moved with the wind | 14 | 0.25 | 0.19 |
| Land pattern only | never above | 0.11 | 0.11 |

"Best lift found" compares the 5% of squares that look best in the copy with the true best 5%: 0 is chance
and 1 is perfect. It uses 20 squares per picture, so single values are noisy.

## What it means

- **Drift matters first.** A 1 m/s wind error moves the whole picture by 600 m in 10 minutes, which
  is enough to miss. Corrected with the true wind error, the same run stays useful for most of an hour. A glider can
  measure the wind it needs for this, with some error.
- **Moving an old picture with the wind works for about 10 minutes.** After that, a model started from a 1 to 2 km picture does better.
- **The start must resolve single thermals.** Knowing the air at 4 km gives little more than the land pattern.
- **This is a best case.** The copy uses the same equations as the "truth", and the blurred starts still
  include wind and temperature at every height. Cloud pictures show far less, and nothing on blue days.

A lift map for the pilot should therefore be refreshed often, look 0 to 20 minutes ahead, correct its
drift with the measured wind and report likely lift rather than exact spots.

## Is the model realistic?

One day (florida 2024-10-22) on a 9.6 km square at two grid sizes. Updraft areas and peaks are compared at 100 m.

| | 100 m cells | 50 m cells | Published |
| --- | ---: | ---: | ---: |
| Peak vertical-speed variance (w*²) | 0.37 | 0.42 | about 0.4 |
| Skewness at mid depth | 1.07 | 0.93 | 0.5 to 1.5 |
| Area above 0.5 w* | 0.19 | 0.19 |  |
| Area above 1 w* | 0.08 | 0.07 |  |
| Strong updrafts per depth² | 1.62 | 1.36 |  |

The published values are the usual textbook range. The finer grid changes the area of strong updraft by under 2%, and
the number of strong updrafts by 16%. One small square holds few updrafts, so part of that is chance.

## Speed on the RTX 4070

Pilot training shared the card during these timings, so they are rough and the card could do somewhat better.

| Square | Cells | Faster than real time | Memory |
| --- | --- | ---: | ---: |
| 12.8 km | 100 m, 64 levels | 38x | 0.2 GB |
| 25.6 km | 100 m, 64 levels | 35x | 0.7 GB |
| 38.4 km | 100 m, 64 levels | 10x | 1.6 GB |
| 51.2 km | 200 m, 48 levels | 88x | 0.5 GB |

From the 25.6 km run, a 50 km square at 100 m should run about 9 times faster than real time in 3 GB. A 100 km
square would need about 11 GB and run about 2 times faster than real time. At 50 m cells with twice the levels, each
costs about 16 times more, so even 50 km would be slower than real time. These are estimates and were not run.

Reproduce with `experiments/world_predict.py twins`, then `aligned`, `grid`, `speed` and `report`. All numbers
are in [predictability.json](predictability.json).
