import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from neural_snake.game import Game
from neural_snake.opponents import BattlesnakeOpponent, parse_external, payload
from neural_snake.opponent_manager import OpponentManager, RECIPES, StartupCancelled
from neural_snake.rotation import validate_pools


def test_auto_refs_distinct_and_allowlisted():
    validate_pools(["battlesnake:snork@auto","battlesnake:snek@auto"],
                   ["battlesnake:hovering-hobbs@auto"],1)
    with pytest.raises(ValueError,match="Unknown"):
        parse_external("battlesnake:unknown@auto")
    with pytest.raises(ValueError):
        validate_pools(["battlesnake:snork@auto","battlesnake:snek@auto"],
                       ["battlesnake:snork@http://localhost:8103"],1)


def test_existing_snork_binary_reused_and_owned_process_closed(tmp_path,monkeypatch):
    root=tmp_path/"cache"
    path=root/"wrenger-snork"
    binary=path/"target/release/server"
    import sys
    if sys.platform=="win32":
        binary=binary.with_suffix(".exe")
    binary.parent.mkdir(parents=True)
    binary.touch()
    manager=OpponentManager(tmp_path,root=root)
    monkeypatch.setattr(manager,"source",lambda repo:(path,"revision"))
    monkeypatch.setattr(manager,"command",lambda *a,**kw:pytest.fail("Must reuse compiled server"))
    calls=[]
    stages=[]
    manager.on_stage=stages.append
    proc=SimpleNamespace(poll=lambda:None)
    def spawn(args,**kwargs):
        calls.append(args)
        return proc
    monkeypatch.setattr("neural_snake.opponent_manager.subprocess.Popen",spawn)
    monkeypatch.setattr("neural_snake.opponent_manager.free_port",lambda:8103)
    monkeypatch.setattr(BattlesnakeOpponent,"check",lambda self:None)
    monkeypatch.setattr(manager,"stop_process",lambda p:calls.append(p))
    with manager:
        ref=manager.start("snork")
        assert ref=="battlesnake:snork@http://127.0.0.1:8103"
        assert stages==["source","build","launch","api"]
        assert calls==[[str(binary),"--host","127.0.0.1:8103"]]
    assert calls[-1] is proc


def test_cleanup_on_failed_resolve_and_stop(tmp_path,monkeypatch):
    manager=OpponentManager(tmp_path)
    cleaned=[]
    def start(slug):
        manager.stack.callback(cleaned.append,slug)
        return f"battlesnake:{slug}@http://localhost:8103"
    monkeypatch.setattr(manager,"start",start)
    def failure(bot):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(manager,"preflight",failure)
    with pytest.raises(RuntimeError,match="unavailable"):
        with manager:
            manager.resolve(["battlesnake:snork@auto"])
    assert cleaned==["snork"]
    (tmp_path/"stop.request").touch()
    with pytest.raises(StartupCancelled):
        manager.resolve(["battlesnake:snork@auto"])
    assert cleaned==["snork"]


def test_manual_preflight_supports_204_and_does_not_own_server(tmp_path):
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"apiversion":"1"}')
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path,data))
            self.send_response(200 if self.path=="/move" else 204)
            self.end_headers()
            if self.path=="/move":
                self.wfile.write(b'{"move":"up"}')
        def log_message(self,*args):
            pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    ref=f"battlesnake:manual@http://127.0.0.1:{server.server_port}"
    try:
        with OpponentManager(tmp_path,players=4) as manager:
            assert manager.resolve([ref])==[ref]
        BattlesnakeOpponent(ref).check()
        assert [p for p,_ in requests]==["/start","/move","/end"]
        assert requests[1][1]["board"]["width"]==15
        assert len(requests[1][1]["board"]["snakes"])==4
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_robosnake_coordinates_and_actual_caterpillar_port():
    game=Game(players=2,seed=1)
    x,y=game.snakes[1].body[0]
    assert payload(game,1,"id",legacy_y=True)["you"]["head"]=={"x":x,"y":y}
    assert payload(game,1,"id")["you"]["head"]=={"x":x,"y":14-y}
    assert RECIPES["the-very-hungry-caterpillar"][1]==12388


def test_preflight_ends_even_when_start_response_is_lost(tmp_path):
    calls=[]
    class Bot:
        def check(self):
            pass
        def start_game(self,*args):
            calls.append("start")
            raise RuntimeError("start failed")
        def end_game(self,*args):
            calls.append("end")
    with pytest.raises(RuntimeError,match="start failed"):
        OpponentManager(tmp_path).preflight(Bot())
    assert calls==["start","end"]


def test_stop_process_reaps_native_process():
    import os
    import subprocess
    import sys
    proc=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],
                          start_new_session=os.name=="posix")
    try:
        OpponentManager.stop_process(proc)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.skipif(__import__("os").name!="posix",reason="POSIX process groups")
def test_stop_process_signals_group_even_if_parent_has_exited(monkeypatch):
    import signal
    from neural_snake import opponent_manager
    calls=[]
    proc=SimpleNamespace(pid=12345,poll=lambda:0,wait=lambda **kw:0)
    monkeypatch.setattr(opponent_manager.os,"killpg",lambda pid,sig:calls.append((pid,sig)))
    OpponentManager.stop_process(proc)
    assert calls==[(12345,signal.SIGTERM),(12345,signal.SIGKILL)]


@pytest.mark.parametrize("instruction",["RUN   bundle exec rake assets:precompile",
                                        "RUN \\\n  bundle exec rake assets:precompile"])
def test_snek_bootsnap_fix_keeps_upstream_unchanged(tmp_path,instruction):
    from neural_snake.opponent_manager import dockerfile_content
    path=tmp_path/"Dockerfile"
    original=("FROM ruby:3.0\nRUN bundle install\nADD . ./\n"+instruction+"\nCMD [\"server\"]\n").encode()
    path.write_bytes(original)
    fixed=dockerfile_content("snek",path,None)
    assert fixed==original.replace(instruction.encode(),b"ENV DISABLE_BOOTSNAP_COMPILE_CACHE=1\n"+instruction.encode())
    assert path.read_bytes()==original
    assert dockerfile_content("robosnake",path,None)==original
    path.write_bytes(fixed)
    assert dockerfile_content("snek",path,None)==fixed


def test_snek_unknown_dockerfile_fails_explicitly(tmp_path):
    from neural_snake.opponent_manager import dockerfile_content
    path=tmp_path/"Dockerfile"
    path.write_text("FROM ruby:3.0\n")
    with pytest.raises(RuntimeError,match="changed"):
        dockerfile_content("snek",path,None)


def test_caterpillar_bookworm_recipe_preserves_upstream_build_and_tests(tmp_path):
    from neural_snake.opponent_manager import dockerfile_content
    path=tmp_path/"Dockerfile"
    original=(
        "FROM debian:bullseye as builder\n\n"
        "# Update existing packages.\n"
        "RUN apt-get update\nRUN apt-get upgrade -y\n\n"
        "# Install build tools and dev libraries.\n"
        "RUN apt-get install -y g++ cmake git libcurl4-openssl-dev libssl-dev\n"
        "RUN /usr/bin/cmake --config Release -H/src -B/build\n"
        "RUN cmake --build /build --target battlesnake_hungry\n"
        "RUN cd /build/ && /build/battlesnake_hungry_test\n"
        "FROM debian:bullseye\n\n"
        "# Update existing packages.\n"
        "RUN apt-get update\nRUN apt-get upgrade -y\n"
        "COPY --from=builder /build/battlesnake_hungry /app/\n"
        'CMD ["/app/battlesnake_hungry"]\n'
    ).encode()
    path.write_bytes(original)
    fixed=dockerfile_content("the-very-hungry-caterpillar",path,None)
    assert b"bullseye" not in fixed
    assert b"FROM debian:bookworm as builder" in fixed
    assert b"FROM debian:bookworm-slim" in fixed
    assert fixed.count(b"RUN apt-get update && apt-get install")==2
    assert b"libssl3 libcurl4" in fixed
    assert b"RUN /usr/bin/cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release" in fixed
    assert b"cmake --config Release" not in fixed
    assert b"sed -i 's/const Point& neck = /const Point neck = /'" in fixed
    assert fixed.index(b"sed -i")<fixed.index(b"RUN /usr/bin/cmake -S")
    assert b"grep -Fqx '    const Point neck = you_.body.Head().Next().Pos();'" in fixed
    assert b"RUN cmake --build /build --target battlesnake_hungry" in fixed
    assert b"RUN cd /build/ && /build/battlesnake_hungry_test" in fixed
    assert b"RUN ldd /app/battlesnake_hungry" in fixed
    assert b'CMD ["/app/battlesnake_hungry"]' in fixed
    assert path.read_bytes()==original
    path.write_bytes(fixed)
    assert dockerfile_content("the-very-hungry-caterpillar",path,None)==fixed


def test_caterpillar_unknown_legacy_recipe_rejected(tmp_path):
    from neural_snake.opponent_manager import dockerfile_content
    path=tmp_path/"Dockerfile"
    path.write_text("FROM debian:bullseye\n")
    with pytest.raises(RuntimeError,match="changed"):
        dockerfile_content("the-very-hungry-caterpillar",path,None)
