"""Atlas-based anatomical labelling of intracranial electrode contacts.

Coordinates come from LeGUI (SPM12 normalisation, MNI152); labels come from atlas
volumes queried at those coordinates.  Replaces the hand-assigned `primary_roi`
strings in `main/data/{PAT}/{PAT}_*channels.pkl`.
"""

__version__ = "0.1.0"
