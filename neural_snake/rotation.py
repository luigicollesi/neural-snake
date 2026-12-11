"""Fair rotation and consecutive-win stopping rule."""
from pathlib import Path
import hashlib
import zipfile


class Rotation:
    def __init__(self, count, slots):
        if slots not in (1, 3) or count < 2*slots:
            raise ValueError(f"Training needs at least {2*slots} distinct opponents")
        self.count, self.slots, self.cursor = count, slots, 0

    def next(self):
        lineup = tuple((self.cursor+i) % self.count for i in range(self.slots))
        self.cursor = (self.cursor+self.slots) % self.count
        return lineup


class MatchGoal:
    def __init__(self, count, limit=None):
        if count < 1 or (limit is not None and limit < 1):
            raise ValueError("Invalid match goal")
        self.count, self.limit = count, limit
        self.matches = self.streak = 0
        self.covered = set()
        self.reason = None

    def record(self, lineup, won):
        if self.reason:
            raise RuntimeError("Training goal already reached")
        lineup = tuple(lineup)
        if not lineup or len(set(lineup)) != len(lineup) or any(i not in range(self.count) for i in lineup):
            raise ValueError("Invalid opponent lineup")
        self.matches += 1
        if won:
            self.streak += 1
            self.covered.update(lineup)
        else:
            self.streak = 0
            self.covered.clear()
        if len(self.covered) == self.count:
            self.reason = "all_opponents_beaten"
        elif self.limit is not None and self.matches >= self.limit:
            self.reason = "match_limit"
        return self.reason


def validate_pools(training, validation, slots):
    if len(training) < 2*slots or len(validation) < slots:
        raise ValueError(f"Select at least {2*slots} training and {slots} validation checkpoints")
    validate_distinct_refs([*training,*validation])


def validate_distinct_refs(refs):
    """Reject duplicate identities, endpoints and identical policy payloads."""
    from .opponents import parse_external
    seen = set()
    for path in refs:
        external = parse_external(path)
        if external:
            slug, url = external
            keys = {("slug",slug)}
            if url != "auto":
                keys.add(("url",url))
        else:
            # Hash policy payload, not ZIP metadata or optimizer state.
            try:
                with zipfile.ZipFile(path) as archive:
                    with archive.open("policy.pth") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except (zipfile.BadZipFile, KeyError) as exc:
                raise ValueError(f"Invalid PPO checkpoint: {path}") from exc
            keys = {("policy",digest)}
        if seen & keys:
            raise ValueError(f"Duplicate opponent or overlapping pools: {path}")
        seen.update(keys)


def validation_lineups(count, slots, rounds):
    if count < slots or rounds < 1:
        raise ValueError("Invalid validation pool")
    for r in range(rounds):
        for start in range(0, count, slots):
            yield tuple((r+start+i) % count for i in range(slots))
