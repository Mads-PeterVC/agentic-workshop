# Review of the observation layout

The stabilization pass can extract the energy layout and an independent
batch covariance without choosing a force Jacobian implementation. The
current paired diagonal prediction path is useful for force uncertainty
and serves a different query from a rectangular training covariance.
Keep both operations explicit.

The force selection must be independent of energy selection, and masking
must happen on observation rows. Dropping masked atoms from a graph would
change the environment of atoms with retained labels. Keep the existing
energy-only filtering before featurization during the extraction. Switch
to retaining the union of selected structures when force training is added.

For exact inference, keep noise out of the latent cross-covariance. For
the future sparse formulations, carry the geometry-independent
composition basis as a separate finite-dimensional prior term, so its
energy covariance is represented and its force rows are zero.

## Decisions for force training

- Use a shared Gaussian noise standard deviation for labelled Cartesian
  force components. Initialize it from the spread after subtracting the
  prior mean's forces. Retain a positive fallback for a constant residual
  and an explicit override.
- Use Lennard–Jones argon clusters for the end-to-end comparison.
  Hold the train/test split, energy labels, and kernel settings fixed.
  Require a decrease in held-out force RMSE when training includes forces
  and report energy RMSE for both fits.
- Start with the float64 derivative conventions from milestone 2. Choose
  separate absolute and relative tolerances for the energy–force and
  force–force blocks from a finite-difference step sweep on the independent
  reference before implementing the comparisons.
