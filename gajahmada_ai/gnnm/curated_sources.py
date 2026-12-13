from __future__ import annotations

import re
from typing import Any, Dict, Tuple


def license_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


CURATED_TOPIC_SOURCES: Tuple[Dict[str, Any], ...] = (
    {
        "repo_id": "Hoedhud/datasets-tourism",
        "revision": "90d82ef05f0c048d5d43838b5d0623ba16a68d7c",
        "category": "tourism",
        "slot_weight": 0.05,
        "language": "id",
        "license_groups": (
            ("CC-BY-4.0", 5, "CC-BY-4.0"),
            ("CC-BY-SA-4.0 (Wikivoyage Contributors)", 47, "CC-BY-SA-4.0"),
        ),
    },
    {
        "repo_id": "Hoedhud/datasets-cybersecurity",
        "revision": "ad1a50ddf6de80f60473324db57f9bc705533377",
        "category": "knowledge",
        "slot_weight": 0.05,
        "language": "en",
        "license_groups": (
            ("CC-BY-SA-4.0 / Reference Framework", 2, None),
            ("MITRE ATT&CK Terms of Use", 43, None),
            ("Public Domain / Reference Framework", 1, None),
            ("Reference Framework", 1, None),
        ),
    },
    {
        "repo_id": "Hoedhud/bitcoin-bips",
        "revision": "9441b98d1ebcf452f8c6b7a97a3f4641511bd3fd",
        "category": "knowledge",
        "slot_weight": 0.05,
        "language": "en",
        "license_groups": (
            ("BSD-2-Clause", 757, "BSD-2-Clause"),
            ("BSD-2-Clause OR OPUBL-1.0", 82, None),
            ("BSD-3-Clause", 525, "BSD-3-Clause"),
            ("BSD-3-Clause OR CC0-1.0", 66, None),
            ("CC-BY-4.0", 32, "CC-BY-4.0"),
            ("CC-BY-SA-4.0", 40, "CC-BY-SA-4.0"),
            ("CC0-1.0", 310, "CC0-1.0"),
            ("CC0-1.0 OR FSFAP", 22, None),
            ("CC0-1.0 OR MIT", 83, None),
            ("MIT", 38, "MIT"),
            ("PD", 303, None),
            ("Unspecified (check original BIP file)", 206, None),
        ),
    },
)
