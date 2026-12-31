# Check a surface against CT

The synthetic walkthrough and letter scoring need no scan access. The side, layer and raw cross-section tools read the scan to check physical support for a mark. Choose the exact reconstruction, level and voxel pitch associated with the surface. A matching specimen name alone cannot establish registration.

## Use a local mirror

Copy [the example manifest](../kit/VOLUMES.json) outside the checkout. Replace the example fields with the scan alias, relative Zarr directory, base level and pitch at that level in micrometres. Each level lists the permitted **whole chunks** in Z, Y, X index order. Include interpolation neighbors and the full cross-section footprint. The example uses an artificial volume with one permitted chunk on each of two levels.

```sh
export HUNT_CT_MANIFEST=/absolute/path/to/volumes.json
export HUNT_CT_ROOT=/absolute/path/to/scan-mirror
unset HUNT_CT_PUBLIC
```

The resulting path is `$HUNT_CT_ROOT/<volume>/<level>/.zarray` plus the chunk files. For a local level entirely within your authorized scope you can set `"chunks": {"0": "all-local"}`. The reader expects unfiltered, C-order Zarr v2 arrays with three axes and unsigned 8- or 16-bit samples. For 16-bit samples it uses the high byte. Some geometry tools require cubic 128-voxel chunks.

Use the alias in place of the scan argument in `onelayer.py` and in the `scan` field of a raw-check job. The side check uses the exact geometry stem, such as `demo__sheet`, in the job's `geo/` directory. The bend check can use a coarser level, so include its level in the manifest. Use a fresh output directory for each raw check.

## Optional public bucket

If the volume and requested footprint are approved for remote access, use its exact public bucket path of the form `SPECIMEN/volumes/VOLUME.zarr`, add `"public_bucket": true` to that entry and enumerate the permitted chunks for each required level. Then set `HUNT_CT_PUBLIC=1` and unset `HUNT_CT_ROOT`. There is no automatic network fallback. Only the Vesuvius Challenge open data bucket is supported. See the [data terms](https://scrollprize.org/data).

An absent level, disallowed chunk or unsupported scan format leaves a check incomplete. Report the missing evidence. Never fill a missing scan sample with an assumed blank.
