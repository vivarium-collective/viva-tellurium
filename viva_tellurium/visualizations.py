"""Visualization Step subclasses for viva-tellurium.

Visualizations follow the pbg-superpowers new-style contract: each
subclass implements ``accumulate(state)`` to buffer per-step numeric
data (like an Emitter) and ``render()`` to build the Plotly figure once
at end-of-run, returning the HTML string. The base orchestrator owns the
per-tick path (it calls ``accumulate`` each step and ``render`` once), so
subclasses do NOT override ``update()``. The composite spec wires the
input ports to store paths.

See viva_superpowers.visualization for the base-class contract.
"""
from __future__ import annotations

import json

from viva_superpowers.visualization import Visualization


class SpeciesTimeSeriesPlots(Visualization):
    """Time-series HTML plot of TelluriumProcess's species concentrations.

    Buffers the `species` map (and optionally `time`) at each step into
    per-species trajectories, then renders a single Plotly HTML figure at
    end-of-run. Downstream consumers (dashboards, notebook viewers) read
    the rendered 'html' from the wired store.
    """

    config_schema = {
        'title': {'_type': 'string', '_default': 'Tellurium species trajectories'},
        # Labels for the bulk species Array leaf (ordered by
        # getFloatingSpeciesIds), used to name the unnamed array samples in
        # accumulate(). Absent or length-mismatched falls back to S1..Sn; a
        # legacy map[float] input ignores this (it carries its own names).
        'species_names': {'_type': 'list[string]', '_default': []},
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.times: list[float] = []
        # species_id -> list of values, lazily populated as new species appear
        self.history: dict[str, list[float]] = {}

    def inputs(self):
        # Accept the bulk Array species leaf (the post-#26 default, ordered by
        # getFloatingSpeciesIds) as well as a legacy map[float]; accumulate()
        # coerces both into a name->value sample.
        return {
            'species': 'array[float]',
            'time': 'float',
        }

    def accumulate(self, state):
        t = state.get('time')
        if t is None:
            t = float(len(self.times))
        self.times.append(float(t))

        # Coerce species into a {name: value} sample. The bulk leaf arrives as a
        # numpy Array (no names), so label it from the ``species_names`` config
        # (ordered by getFloatingSpeciesIds) when given, else S1..Sn. A legacy
        # map[float] is used as-is. ``x or {}`` is unsafe here — a numpy array's
        # truth value is ambiguous — so branch on the type explicitly.
        species = state.get('species')
        if isinstance(species, dict):
            sample = {k: float(v) for k, v in species.items()}
        elif species is None:
            sample = {}
        else:
            vals = [float(x) for x in list(species)]
            names = (self.config or {}).get('species_names')
            if not names or len(names) != len(vals):
                names = [f"S{i + 1}" for i in range(len(vals))]
            sample = dict(zip(names, vals))

        # Extend any newly-seen species with zeros so series stay aligned.
        n = len(self.times)
        for sid in sample:
            if sid not in self.history:
                self.history[sid] = [0.0] * (n - 1)
        # Append the current sample for every known species.
        for sid in list(self.history.keys()):
            v = sample.get(sid)
            self.history[sid].append(float(v) if v is not None else 0.0)

    def render(self):
        # Serialize the figure with json.dumps rather than repr()/string
        # concatenation: it produces valid JSON (repr emits Python list syntax
        # and non-JSON floats like `nan`/`inf`), and it escapes the title into
        # the layout instead of interpolating it raw into the script.
        title = (self.config or {}).get('title', 'Tellurium species trajectories')
        traces = [
            {'x': self.times, 'y': ys, 'type': 'scatter',
             'mode': 'lines', 'name': sid}
            for sid, ys in self.history.items()
        ]
        layout = {
            'title': title,
            'margin': {'l': 55, 'r': 15, 't': 35, 'b': 40},
            'xaxis': {'title': 'time'},
            'yaxis': {'title': 'concentration'},
            'legend': {'orientation': 'h', 'y': -0.2},
        }
        config = {'responsive': True, 'displayModeBar': False}
        return (
            '<div id="stsp" style="height:380px"></div>'
            '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'
            f'<script>Plotly.newPlot("stsp",{json.dumps(traces)},'
            f'{json.dumps(layout)},{json.dumps(config)});</script>'
        )
