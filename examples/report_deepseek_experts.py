"""Summarize verified V4.1 Flash 1214 expert reads without including generated text."""
import argparse
import json
from pathlib import Path
import re

ROW_BYTES = 18_800_640


def profiles(text):
    for block in text.split("V4.1 profile | ")[1:]:
        lines = block.splitlines()
        core = re.search(r'(\d+) after first in ([\d.]+)s .*? (\d+) reads', lines[0])
        if not core or int(core[1]) == 0:
            continue
        n, seconds, missed = int(core[1]), float(core[2]), int(core[3])
        prefetch = re.search(r'Expert prefetch .*?scheduled (\d+) .*?used (\d+)', block)
        if not prefetch:
            continue
        sent, used = map(int, prefetch.groups())
        suffix = re.search(r'Expert suffix .*?sent (\d+) .*?matched (\d+) .*?gated (\d+)', block)
        bank = re.search(r'([\d.]+) ms/token in bank', block)
        split = re.search(r'V4.1 split .*? read ([\d.]+)', block)
        # Scheduled rows include cancellations. The result estimates logical
        # expert traffic, not device bytes or a whole-request measurement.
        yield dict(decoded=n, decode_s=seconds, misses=missed, scheduled=sent, used=used,
                   unused=sent-used, coverage=used/missed if missed else None,
                   precision=used/sent if sent else None,
                   required_MB_token=missed*ROW_BYTES/n/1e6,
                   scheduled_MB_token=(missed+sent-used)*ROW_BYTES/n/1e6,
                   bank_ms_token=float(bank[1]) if bank else None,
                   demand_ms_token=float(split[1]) if split else None,
                   suffix_sent=int(suffix[1]) if suffix else 0,
                   suffix_matched=int(suffix[2]) if suffix else 0,
                   gated=int(suffix[3]) if suffix else 0)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('log', type=Path)
    args = cli.parse_args()
    for profile in profiles(args.log.read_text()):
        print(json.dumps(profile))
