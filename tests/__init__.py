"""Pengaman seluruh uji: kredensial Neo4j palsu di lingkungan (dibaca lebih dulu daripada `.env`) dan Neo4j tiruan di memori
menggantikan `open_driver`, jadi uji tidak pernah menyentuh Neo4j sungguhan. Uji yang menguji `open_driver` asli memakai
`REAL_OPEN_DRIVER`."""
import os

from agentic_ds.common import neo4j_store
from tests import fake_neo4j

os.environ.update(fake_neo4j.FAKE_SETTINGS)
REAL_OPEN_DRIVER = neo4j_store.open_driver
neo4j_store.open_driver = fake_neo4j.SERVER.driver
