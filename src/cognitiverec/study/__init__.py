"""A small user study that collects real responses to exploration, with logged propensities.

Offline data cannot show how people react to films a model would not normally show. This study
shows each participant a list that mixes Model C's top films with randomly drawn exploration
films, records the probability with which each exploration film was chosen, and asks how the
participant feels about every film. Because slot type and exploration pool are randomised with
known probabilities, the arms can be compared directly, and logged policies can be replayed
offline (Li et al., 2011). See STUDY.md for the protocol and data-protection notes.
"""
