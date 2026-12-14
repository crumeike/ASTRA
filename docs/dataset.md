# Dataset

> **Availability:** the Quad-State Tornado Damage (QSTD) and
> Tuscaloosa-Moore Tornado Damage (TMTD) datasets described in the paper are
> pending publication. Access details will be added to this repository when
> they are released.

## QSTD

5,517 street-view images derived from geotagged imagery collected after the
December 2021 Quad-State tornado outbreak, labeled with the IN-CORE
component-based taxonomy extended with an undamaged and a debris class.

## TMTD

2,393 images from the Tuscaloosa and Moore tornadoes, used only for
zero-shot cross-event evaluation (no training).

## Damage taxonomy

| Label | Class | Description |
| --- | --- | --- |
| DS0 | Undamaged | No visible tornado-induced structural damage. |
| DS1 | Slight | Minor roof-covering or single window/door failure. |
| DS2 | Moderate | Multiple component failures, partial roof-covering loss. |
| DS3 | Extensive | Major roof-covering and sheathing loss. |
| DS4 | Complete | Roof-to-wall connection failure or collapse. |
| DS5 | Debris | Non-structural: obstruction, debris, or no building. |

## Frame-disjoint split

Used for the scene-level sensitivity analysis (Section 6.5, Appendix A.3).
Images are grouped by the filename prefix up to `_vPoint_<n>` and split
~70/15/15 with `StratifiedGroupKFold` (seed 42), so that no group appears in
more than one split. Images that share a filename across the source splits are
kept and renamed `<name>_dupN<ext>`.

```bash
python scripts/make_frame_disjoint_split.py --src data/qstd --dst data/qstd_framedisjoint
```

| Option | Description |
| --- | --- |
| `--seed` | Random seed (default 42) |
| `--val-frac`, `--test-frac` | Split fractions (default 0.15 each) |
| `--copy-mode` | `copy` (default) or `symlink` |
| `--from-assignment` | Rebuild a split from an existing `split_assignment.csv` |
| `--dry-run` | Write the assignment files without copying images |

Outputs: the `train/valid/test/<class>/` image tree, `split_assignment.csv`
and `frames_{train,valid,test}.txt`. The split used in the paper contains
3,916 / 788 / 813 images (2,662 / 532 / 533 groups).
