"""Build a small, shareable demo capture from the processed test split.

Adds plausible Source IP / Destination IP columns so the network map, device
inspector and threat feed all have something to display. The endpoint story is
deliberately realistic: a handful of attacker hosts, servers that receive the
attacks, and mostly clean internal workstations.

The routing is deliberately narrow (each workstation has one primary server and
one primary internet peer) so the topology reads as a network instead of a web.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.parquet"
OUT = ROOT / "data" / "samples" / "demo_capture.csv"

rng = np.random.default_rng(7)
df = pd.read_parquet(TEST)

# Realistic class balance: the full CICIDS split is roughly 78% benign, so the
# demo keeps benign traffic dominant while every attack family still appears.
parts = [df[df["Attack Type"].astype(int) == 0].sample(2_600, random_state=7)]
for _, group in df[df["Attack Type"].astype(int) != 0].groupby("Attack Type"):
    parts.append(group.sample(min(len(group), 55), random_state=7))
sample = pd.concat(parts).sample(frac=1, random_state=7).reset_index(drop=True)

# Small, legible topology: one gateway, four servers, ten workstations and a
# handful of external hosts. Two workstations are already compromised.
servers = [f"10.0.12.{i}" for i in range(10, 14)]
workstations = [f"10.0.20.{i}" for i in range(21, 31)]
infected = workstations[:2]
clean_ws = workstations[2:]
gateway = "10.0.0.1"
benign_internet = [f"203.0.113.{i}" for i in range(11, 15)]
attackers = [f"203.0.113.{i}" for i in range(201, 204)]

# Each clean host talks to one primary server and one external peer.
primary_server = {ws: servers[i % len(servers)] for i, ws in enumerate(clean_ws)}
primary_internet = {ws: benign_internet[i % len(benign_internet)] for i, ws in enumerate(clean_ws)}

# Attacker host and target server per attack family (code -> source, target).
attack_route = {
    1: (attackers[0], servers[0]),   # Botnet
    2: (attackers[1], servers[1]),   # DDoS
    3: (attackers[2], servers[2]),   # DoS GoldenEye
    4: (attackers[2], servers[2]),   # DoS Hulk
    5: (attackers[2], servers[2]),   # DoS Slowhttptest
    6: (attackers[2], servers[2]),   # DoS Slowloris
    7: (infected[0], servers[3]),    # FTP-Patator
    8: (attackers[0], servers[0]),   # Infiltration / Heartbleed
    9: (infected[1], servers[3]),    # PortScan
    10: (infected[1], servers[3]),   # SSH-Patator
    11: (attackers[1], servers[1]),  # Web Attack
}

srcs, dsts = [], []
for code in sample["Attack Type"].astype(int):
    if code == 0:
        ws = str(rng.choice(clean_ws))
        roll = rng.random()
        if roll < 0.55:
            srcs.append(ws)
            dsts.append(gateway)
        elif roll < 0.85:
            srcs.append(ws)
            dsts.append(primary_server[ws])
        else:
            srcs.append(ws)
            dsts.append(primary_internet[ws])
    else:
        source, target = attack_route.get(code, (attackers[0], servers[0]))
        srcs.append(source)
        dsts.append(target)

sample.insert(0, "Source IP", srcs)
sample.insert(1, "Destination IP", dsts)
OUT.parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(OUT, index=False)
print(f"wrote {OUT} · {len(sample):,} rows · {OUT.stat().st_size / 1024:.0f} KB")
