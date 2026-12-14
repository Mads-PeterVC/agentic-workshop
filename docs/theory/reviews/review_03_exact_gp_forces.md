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

The force-noise initialization, analytic-potential comparison dataset,
and derivative tolerances require review with the full force-training
implementation proposal. They do not affect the energy-only extraction.
