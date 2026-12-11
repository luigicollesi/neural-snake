import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from neural_snake.opponents import (BattlesnakeOpponent, load_catalogue,
    save_catalogue, catalogue_refs, parse_external)
from neural_snake.env import SnakeEnv
from neural_snake.rotation import validate_pools


def test_catalogue_persistence(tmp_path):
    path = tmp_path/"catalogue.json"
    rows = load_catalogue(path)
    assert len(rows) == 9 and len(catalogue_refs(rows,"training")) == 6
    rows[0]["url"] = "http://localhost:9000"
    save_catalogue(rows,path)
    assert load_catalogue(path) == rows
    assert len(catalogue_refs(rows,"training")) == 6


def test_pool_rejects_same_endpoint_and_remote():
    with pytest.raises(ValueError):
        parse_external("battlesnake:x@http://example.com:8000")
    with pytest.raises(ValueError):
        validate_pools(["battlesnake:a@http://localhost:9000",
                        "battlesnake:b@http://127.0.0.1:9000"],
                       ["battlesnake:c@http://localhost:9001"],1)


def test_http_lifecycle_and_coordinates():
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"apiversion":"1"}')
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path,data))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"move":"up"}')
        def log_message(self,*args):
            pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        bot=BattlesnakeOpponent(f"battlesnake:test@http://127.0.0.1:{server.server_port}/bot")
        bot.check()
        env=SnakeEnv(players=2, opponent=bot, max_turns=1)
        env.reset(seed=2)
        x,y=env.game.snakes[1].body[0]
        env.step(0)
        env.close()
        assert [r[0] for r in requests]==["/bot/start","/bot/move","/bot/end"]
        assert requests[1][1]["you"]["head"]=={"x":x,"y":14-y}
        assert len(requests[1][1]["board"]["snakes"])==2
        assert len({r[1]["game"]["id"] for r in requests})==1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
