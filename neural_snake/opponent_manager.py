"""Launch only selected opponents, reusing the persistent Snake Zoo cache."""
from contextlib import ExitStack
import hashlib
import os
import re
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from .game import Game
from .opponents import BattlesnakeOpponent, parse_external

# Known repositories, container ports, routes, optional build recipes.
RECIPES = {
    "robosnake": ("smallsco/robosnake",80,"",None),
    "snek": ("jhawthorn/snek",3000,"",None),
    "snork": ("wrenger/snork",5001,"",None),
    "untimely-neglected-wearable": ("altersaddle/untimely-neglected-wearable",8080,"",
        'FROM python:3.10-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nCMD ["python","server.py"]\n'),
    "nessegrev-expert": ("Nettogrof/nessegrev-java-dev",8084,"",
        'FROM maven:3.9-eclipse-temurin-17 AS build\nWORKDIR /app\nCOPY . .\nRUN mvn -B -Dmaven.test.skip=true package\nFROM eclipse-temurin:17-jre\nWORKDIR /app\nCOPY --from=build /app/target/snake-java.jar ./snake.jar\nCOPY Expert.properties logging.properties ./\nCMD ["java","-Djava.util.logging.config.file=logging.properties","-jar","snake.jar","Expert"]\n'),
    "the-very-hungry-caterpillar": ("TheApX/battlesnake-hungry",12388,"",None),
    "battlesnake-minimax": ("calvinl4/battlesnake-winter-2022",3000,"",
        'FROM node:22-bookworm-slim\nWORKDIR /app\nCOPY package*.json ./\nRUN npm ci --omit=dev\nCOPY . .\nCMD ["node","index.js"]\n'),
    "hovering-hobbs": ("coreyja/battlesnake-rs",8000,"/hovering-hobbs",None),
    "improbable-irene": ("coreyja/battlesnake-rs",8000,"/improbable-irene",None),
}

 
def dockerfile_content(slug, path, recipe):
    if recipe is not None:
        return recipe.encode()
    if not path.is_file():
        raise RuntimeError(f"Missing Dockerfile: {path}")
    content=path.read_bytes()
    if slug=="snek" and b"DISABLE_BOOTSNAP_COMPILE_CACHE" not in content:
        # Bootsnap 1.7.5 cannot serialize some instruction sequences on Ruby 3.0.
        # Keep the locked dependencies and upstream strategy unchanged.
        # Insert after dependency installation so previous build layers can be reused.
        pattern=rb"(?m)^RUN[ \t]+(?:\\\r?\n[ \t]*)?bundle exec rake assets:precompile[ \t]*\r?$"
        content, count = re.subn(pattern,lambda m:b"ENV DISABLE_BOOTSNAP_COMPILE_CACHE=1\n"+m.group(),content,count=1)
        if count!=1:
            raise RuntimeError("Snek Dockerfile changed; cannot apply Bootsnap compatibility fix safely")
    if slug=="the-very-hungry-caterpillar" and b"FROM debian:bullseye" in content:
        # Bullseye LTS ended in 2026; use the same supported distribution in
        # both stages to avoid mixing compiler/runtime ABIs.
        normalized=content.replace(b"\r\n",b"\n")
        builder=(b"FROM debian:bullseye as builder\n\n"
                 b"# Update existing packages.\n"
                 b"RUN apt-get update\nRUN apt-get upgrade -y\n\n"
                 b"# Install build tools and dev libraries.\n"
                 b"RUN apt-get install -y g++ cmake git libcurl4-openssl-dev libssl-dev")
        runtime=(b"FROM debian:bullseye\n\n"
                 b"# Update existing packages.\n"
                 b"RUN apt-get update\nRUN apt-get upgrade -y")
        if normalized.count(builder)!=1 or normalized.count(runtime)!=1:
            raise RuntimeError("Caterpillar Dockerfile changed; cannot apply Debian compatibility fix safely")
        content=normalized.replace(builder,
            b"FROM debian:bookworm as builder\n\n"
            b"RUN apt-get update && apt-get install -y g++ cmake git libcurl4-openssl-dev libssl-dev "
            b"&& rm -rf /var/lib/apt/lists/*")
        content=content.replace(runtime,
            b"FROM debian:bookworm-slim\n\n"
            b"RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libssl3 libcurl4 "
            b"&& rm -rf /var/lib/apt/lists/*")
        # Configure a single-config Linux build using CMAKE_BUILD_TYPE.
        # --config is only accepted by cmake --build, not configure.
        old_config=b"RUN /usr/bin/cmake --config Release -H/src -B/build\n"
        new_config=b"RUN /usr/bin/cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release\n"
        if content.count(old_config)==1:
            content=content.replace(old_config,new_config)
        elif content.count(new_config)!=1:
            raise RuntimeError("Caterpillar CMake configure command changed")
        # Piece::Next() returns a temporary; Pos() returns a reference to its
        # member. Copy the Point before destruction (upstream neck test fails
        # with the dangling reference in optimized builds). Patch only the
        # copied source inside the image, not the persistent Git checkout.
        neck_fix=(
            b"RUN grep -Fqx '    const Point& neck = you_.body.Head().Next().Pos();' /src/move_comparator.cpp "
            b"&& sed -i 's/const Point& neck = /const Point neck = /' /src/move_comparator.cpp "
            b"&& grep -Fqx '    const Point neck = you_.body.Head().Next().Pos();' /src/move_comparator.cpp\n"
        )
        content=content.replace(new_config,neck_fix+new_config)
        # Preserve upstream build/test instructions and fail if shared libraries
        # required by the server are missing in the runtime image.
        copy=b"COPY --from=builder /build/battlesnake_hungry /app/\n"
        if content.count(copy)!=1:
            raise RuntimeError("Caterpillar binary path changed")
        content=content.replace(copy,copy+
            b"RUN ldd /app/battlesnake_hungry > /tmp/hungry-libs && cat /tmp/hungry-libs "
            b"&& ! grep -q 'not found' /tmp/hungry-libs && rm /tmp/hungry-libs\n")
    return content


class StartupCancelled(Exception):
    pass


def cache_root():
    override = os.environ.get("NEURAL_SNAKE_OPPONENT_CACHE")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA",Path.home()/"AppData/Local"))/"snake-zoo"/"repos"
    if sys.platform == "darwin":
        return Path.home()/"Library/Caches/snake-zoo/repos"
    return Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"snake-zoo"/"repos"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


class OpponentManager:
    def __init__(self, output, players=2, root=None):
        self.output = Path(output)
        self.players = players
        self.root = (Path(root) if root else cache_root()).expanduser().resolve()
        self.stack = ExitStack()
        self.on_stage = None

    def stage(self, name):
        if self.on_stage is not None:
            self.on_stage(name)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        self.stack.close()

    def check_stop(self):
        if (self.output/"stop.request").exists():
            raise StartupCancelled("Opponent startup cancelled")

    def command(self, args, *, cwd=None, timeout=1800):
        self.check_stop()
        if not shutil.which(str(args[0])) and not Path(args[0]).is_file():
            raise RuntimeError(f"Missing executable: {args[0]}. Install the required tool first.")
        print("Opponent setup:", " ".join(map(str,args)), flush=True)
        proc = subprocess.Popen(args,cwd=cwd,start_new_session=os.name=="posix")
        try:
            deadline = monotonic()+timeout
            while proc.poll() is None:
                self.check_stop()
                if monotonic()>deadline:
                    raise RuntimeError(f"Setup timed out: {args[0]}")
                sleep(.2)
            if proc.returncode:
                raise RuntimeError(f"Setup failed ({proc.returncode}): {args[0]}; see train.log")
        finally:
            self.stop_process(proc)

    @staticmethod
    def stop_process(proc):
        if os.name=="posix":
            # Cargo/Git can spawn compiler or transport children. Terminate the
            # private process group, never the dashboard's own group.
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            finally:
                # Children may outlive a parent that already handled SIGTERM.
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        elif proc.poll() is None:
            # Windows: taskkill handles descendants of our still-running process.
            try:
                subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
            except (OSError,subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        else:
            proc.wait()

    @staticmethod
    def remove_container(name):
        try:
            result=subprocess.run(["docker","rm","-f","-v",name],stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE,timeout=20,text=True)
            if result.returncode and "No such container" not in result.stderr:
                print(f"Could not remove {name}: {result.stderr}",flush=True)
        except (OSError,subprocess.TimeoutExpired) as exc:
            print(f"Could not remove {name}: {exc}",flush=True)

    def source(self, repository):
        self.root.mkdir(parents=True,exist_ok=True)
        path=self.root/repository.replace("/","-")
        if not path.exists():
            staged=path.with_name(path.name+"-"+uuid4().hex+".partial")
            try:
                self.command(["git","clone","https://github.com/"+repository,str(staged)])
                staged.rename(path)
            finally:
                if staged.exists():
                    shutil.rmtree(staged)
        if not (path/".git").exists():
            raise RuntimeError(f"Not a Git checkout: {path}")
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True,timeout=15).strip()
        print(f"Using {repository} at {revision}",flush=True)
        return path,revision

    def start(self, slug):
        repository, internal, suffix, recipe=RECIPES[slug]
        self.stage("source")
        path,revision=self.source(repository)
        self.stage("build")
        port=free_port()
        proc=None
        if slug=="snork":
            binary=path/"target"/"release"/("server.exe" if sys.platform=="win32" else "server")
            if not binary.is_file():
                self.command(["cargo","build","--release","--bin","server"],cwd=path)
            self.stage("launch")
            with (self.output/f"{slug}.log").open("w",encoding="utf-8") as log:
                proc=subprocess.Popen([str(binary),"--host",f"127.0.0.1:{port}"],cwd=path,
                                      stdout=log,stderr=subprocess.STDOUT,
                                      start_new_session=os.name=="posix",
                                      env={**os.environ,"RUST_LOG":"error"})
            self.stack.callback(self.stop_process,proc)
        else:
            if not shutil.which("docker"):
                raise RuntimeError("Docker is required for managed opponents other than Snork.")
            dockerfile=path/"Dockerfile"
            content=dockerfile_content(slug,dockerfile,recipe)
            key=hashlib.sha256(repository.encode()+revision.encode()+content).hexdigest()[:20]
            image=f"neural-snake-opponents:{key}"
            inspected=subprocess.run(["docker","image","inspect",image],stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,timeout=20)
            if inspected.returncode:
                build=["docker","build","-t",image]
                if recipe is None and content==dockerfile.read_bytes():
                    self.command([*build,"-f",str(dockerfile),str(path)])
                else:
                    generated=self.output/f"{slug}.Dockerfile"
                    generated.write_bytes(content)
                    self.command([*build,"-f",str(generated),str(path)])
            self.stage("launch")
            name=f"neural-snake-{slug}-{uuid4().hex[:12]}"
            self.stack.callback(self.remove_container,name)
            self.command(["docker","run","--detach","--rm","--name",name,
                          "--publish",f"127.0.0.1:{port}:{internal}",
                          "--log-opt","max-size=10m","--log-opt","max-file=2",
                          "--env",f"PORT={internal}",image],timeout=90)
        ref=f"battlesnake:{slug}@http://127.0.0.1:{port}{suffix}"
        self.stage("api")
        bot=BattlesnakeOpponent(ref)
        deadline=monotonic()+90
        while True:
            self.check_stop()
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"{slug} exited during startup; see {slug}.log")
            try:
                bot.check()
                break
            except RuntimeError as exc:
                if monotonic()>=deadline:
                    raise RuntimeError(f"{slug} failed readiness check: {exc}") from exc
                sleep(.5)
        print(f"Opponent ready: {slug} -> {bot.url}",flush=True)
        return ref

    def resolve(self, refs):
        resolved=[]
        for ref in refs:
            self.check_stop()
            external=parse_external(ref)
            if external and external[1]=="auto":
                ref=self.start(external[0])
            if parse_external(ref):
                self.stage("preflight")
                self.preflight(BattlesnakeOpponent(ref))
            resolved.append(ref)
        return resolved

    def preflight(self, bot):
        # Exercise the actual 15x15 payload, rather than metadata alone.
        bot.check()
        game=Game(players=self.players,seed=0)
        game_id=str(uuid4())
        try:
            bot.start_game(game,1,game_id)
            bot.move_game(game,1,game_id)
        except BaseException as exc:
            try:
                bot.end_game(game,1,game_id)
            except Exception as cleanup:
                exc.add_note(f"Preflight cleanup failed: {cleanup}")
            raise
        else:
            bot.end_game(game,1,game_id)
