"""v0.5.0 experimental autonomous calibration: local vision teacher, label provenance, lightweight
classifiers over frozen SigLIP embeddings, and a deterministic, budgeted learning job.

Nothing in this package changes the trusted hierarchy classifier (ai/hierarchy.py), human labels
(calibration_items), duplicate decisions or archives. Candidate classifiers are stored separately and are
only applied when a person explicitly activates one.
"""
