"""Local Battlesnake API adapter and persistent catalogue."""
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit

from .network import frozen_pool

CATALOGUE = (
    ("robosnake", "Robosnake", "Alpha-Beta", "training"),
    ("snek", "Snek", "Heuristics", "training"),
    ("snork", "Snork", "Minimax / Flood Fill", "training"),
    ("untimely-neglected-wearable", "Untimely Neglected Wearable", "Rules / Flood Fill", "training"),
    ("nessegrev-expert", "Nessegrev Expert", "Minimax / Payoff matrix", "training"),
    ("the-very-hungry-caterpillar", "The Very Hungry Caterpillar", "Pathfinding", "training"),
    ("battlesnake-minimax", "Royal Bank of Poogers", "Alpha-Beta", "validation"),
    ("hovering-hobbs", "Hovering Hobbs", "Minimax / Flood Fill", "validation"),
    ("improbable-irene", "Improbable Irene", "MCTS", "validation"),
)
PREFIX = "battlesnake:"


def parse_external(ref):
    if not str(ref).startswith(PREFIX):
        return None
    slug, sep, url = str(ref)[len(PREFIX):].partition("@")
    if not sep or not slug or not url:
        raise ValueError("Expected battlesnake:slug@http://127.0.0.1:PORT[/path]")
    if url == "auto":
        if slug not in {row[0] for row in CATALOGUE}:
            raise ValueError("Unknown managed opponent")
        return slug, url
    parsed = urlsplit(url.rstrip("/"))
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or not parsed.port):
        raise ValueError("Use a local HTTP URL with an explicit port")
    host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
    return slug, f"http://{host}:{parsed.port}{parsed.path.rstrip('/')}"


def opponent_name(ref):
    external = parse_external(ref)
    if external:
        return external[0]
    path = Path(ref)
    return f"{path.parent.name}/{path.name}"


def load_opponents(refs):
    return [BattlesnakeOpponent(ref) if parse_external(ref) else frozen_pool([ref])[0]
            for ref in refs]


def config_path():
    return Path.home() / ".neural-snake" / "opponents.json"


def load_catalogue(path=None):
    path = Path(path) if path else config_path()
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(settings, dict) or any(not isinstance(v,dict) for v in settings.values()):
        raise ValueError("Invalid opponent catalogue")
    return [dict(slug=slug, name=name, strategy=strategy,
                 role=settings.get(slug, {}).get("role", role),
                 url=settings.get(slug, {}).get("url", "auto"))
            for slug, name, strategy, role in CATALOGUE]


def save_catalogue(rows, path=None):
    path = Path(path) if path else config_path()
    settings = {}
    for row in rows:
        if row["role"] not in ("training", "validation", "off"):
            raise ValueError("Invalid opponent role")
        if row["url"]:
            parse_external(f"{PREFIX}{row['slug']}@{row['url']}")
        settings[row["slug"]] = {"role": row["role"], "url": row["url"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    staged.replace(path)


def catalogue_refs(rows, role):
    return tuple(f"{PREFIX}{row['slug']}@{row['url']}" for row in rows
                 if row["role"] == role and row["url"])


def payload(game, player, game_id, legacy_y=False):
    def point(p):
        return {"x": p[0], "y": p[1] if legacy_y else game.size-1-p[1]}

    def snake(i):
        s = game.snakes[i]
        body = [point(p) for p in s.body]
        return dict(id=str(i), name=f"Snake {i}", health=max(0,s.health),
                    body=body, head=body[0], length=len(body), latency="0",
                    shout="", squad="", customizations={"color":"#888888","head":"default","tail":"default"})
    return {
        "game": {"id": game_id, "ruleset": {"name":"standard","version":"neural-snake",
            "settings":{"foodSpawnChance":0,"minimumFood":game.fruit_count,
                        "hazardDamagePerTurn":0,"royale":{"shrinkEveryNTurns":0},
                        "squad":{"allowBodyCollisions":False,"sharedElimination":False,
                                 "sharedHealth":False,"sharedLength":False}}},
                 "map":"standard","timeout":500,"source":"custom"},
        "turn":game.turn,
        "board":{"height":game.size,"width":game.size,
                 "food":[point(p) for p in sorted(game.food)],"hazards":[],
                 "snakes":[snake(i) for i,s in enumerate(game.snakes) if s.alive]},
        "you":snake(player)
    }


class BattlesnakeOpponent:
    def __init__(self, ref):
        self.slug, self.url = parse_external(ref)
        if self.url=="auto":
            raise ValueError("Resolve automatic opponents before loading them")
        self.address = urlsplit(self.url)

    def request(self, route="", data=None):
        connection = http.client.HTTPConnection(self.address.hostname, self.address.port, timeout=2)
        try:
            body = json.dumps(data).encode("utf-8") if data is not None else None
            connection.request("POST" if data is not None else "GET",
                               self.address.path + route or "/", body=body,
                               headers={"Content-Type":"application/json"})
            response = connection.getresponse()
            raw = response.read(65537)
            if not (response.status == 200 or (route in ("/start","/end") and response.status == 204)) or len(raw)>65536:
                raise ValueError(f"HTTP {response.status} or oversized response")
            return raw
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RuntimeError(f"{self.slug} ({self.url}) {route}: {exc}") from exc
        finally:
            connection.close()

    def check(self):
        try:
            if self.slug=="robosnake":
                if self.request("/ping").strip()!=b"ok":
                    raise ValueError("Expected Robosnake ping response")
                return
            info = json.loads(self.request())
            if str(info.get("apiversion")) != "1":
                raise ValueError("Expected Battlesnake API version 1")
        except (ValueError, AttributeError) as exc:
            raise RuntimeError(f"{self.slug}: invalid metadata: {exc}") from exc

    def start_game(self, game, player, game_id):
        self.request("/start", payload(game,player,game_id,legacy_y=self.slug=="robosnake"))

    def move_game(self, game, player, game_id):
        try:
            data = json.loads(self.request("/move", payload(game,player,game_id,legacy_y=self.slug=="robosnake")))
            return ("up","down","left","right").index(data["move"])
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"{self.slug}: invalid move") from exc

    def end_game(self, game, player, game_id):
        self.request("/end", payload(game,player,game_id,legacy_y=self.slug=="robosnake"))
