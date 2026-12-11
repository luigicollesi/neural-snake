"""Desktop dashboard. Launch with python -m neural_snake.dashboard."""
from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BG = "#101720"
PANEL = "#192431"
TEXT = "#e6edf5"
MUTED = "#9aa9ba"
COLORS = ("#48d597", "#5ca5ff", "#f4c85a", "#bd8bfa")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def training_command(output, steps, seed, envs, channels, features, resume="", opponents=()):
    widths = [int(x) for x in channels.split()]
    if (not 1 <= steps <= 100_000_000 or not 0 <= seed <= 2**31-1
            or not 1 <= envs <= 32 or not 1 <= len(widths) <= 8
            or any(not 1 <= x <= 256 for x in widths) or not 1 <= features <= 512):
        raise ValueError("Invalid steps, seed, environment count or architecture")
    cmd = [sys.executable, "-u", "-m", "neural_snake.train",
           "--steps", str(steps), "--seed", str(seed), "--envs", str(envs),
           "--channels", *map(str, widths), "--features", str(features),
           "--output", str(output), "--telemetry"]
    if resume:
        cmd.extend(("--resume", resume))
    for path in opponents:
        cmd.extend(("--opponent", path))
    return cmd


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.directory = None
        self.opponents = ()
        self.replay = None
        self.frame_index = 0
        self.data = None
        self.replay_stamp = None
        self.history_stamp = None
        self.history = []
        root.title("Neural Snake | Local training")
        root.geometry("1200x810")
        root.minsize(900, 650)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=("TkDefaultFont", 10))
        style.configure("TButton", background=PANEL, foreground=TEXT, padding=7)
        style.configure("TEntry", fieldbackground=PANEL, foreground=TEXT)
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="NEURAL SNAKE  /  TRAINING LAB", font=("TkDefaultFont", 18, "bold")).pack(anchor="w")
        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=8)
        self.inputs = {}
        for col, (name, value, width) in enumerate([
            ("Steps", "100000", 12), ("Seed", "42", 8), ("Envs", "4", 5),
            ("CNN widths", "16 16", 12), ("Dense", "32", 7)]):
            ttk.Label(controls, text=name).grid(row=0, column=col, sticky="w", padx=3)
            variable = tk.StringVar(value=value)
            ttk.Entry(controls, textvariable=variable, width=width).grid(row=1, column=col, padx=3, sticky="ew")
            self.inputs[name] = variable
        self.start_button = ttk.Button(controls, text="Start training", command=self.start)
        self.start_button.grid(row=1, column=5, padx=5)
        self.stop_button = ttk.Button(controls, text="Stop & save", command=self.stop, state="disabled")
        self.stop_button.grid(row=1, column=6, padx=5)
        self.resume = tk.StringVar()
        paths = ttk.Frame(outer)
        paths.pack(fill="x", pady=4)
        ttk.Label(paths, text="Resume model").pack(side="left")
        ttk.Entry(paths, textvariable=self.resume).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(paths, text="Browse", command=self.choose_resume).pack(side="left")
        ttk.Button(paths, text="Frozen opponents", command=self.choose_opponents).pack(side="left", padx=5)
        self.opponent_label = ttk.Label(paths, text="Random baseline")
        self.opponent_label.pack(side="left")
        self.status = tk.StringVar(value="Ready — no training started")
        ttk.Label(outer, textvariable=self.status, foreground=MUTED).pack(anchor="w", pady=4)
        self.progress = ttk.Progressbar(outer, maximum=100)
        self.progress.pack(fill="x", pady=4)
        self.metrics = tk.StringVar(value="No metrics yet")
        ttk.Label(outer, textvariable=self.metrics, font=("TkDefaultFont", 11)).pack(anchor="w", pady=5)
        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1, uniform="content")
        content.columnconfigure(1, weight=1, uniform="content")
        content.rowconfigure(1, weight=1)
        bar = ttk.Frame(content)
        bar.grid(row=0, column=0, sticky="ew")
        self.mode = tk.StringVar(value="live")
        ttk.Radiobutton(bar, text="Live sample", value="live", variable=self.mode).pack(side="left")
        ttk.Radiobutton(bar, text="Last recorded match", value="replay", variable=self.mode).pack(side="left")
        self.speed = tk.DoubleVar(value=10)
        ttk.Label(bar, text="Replay FPS").pack(side="left", padx=(8, 2))
        ttk.Scale(bar, from_=1, to=30, variable=self.speed, length=85).pack(side="left")
        self.board = tk.Canvas(content, bg=PANEL, highlightthickness=0)
        self.board.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        charts = ttk.Frame(content)
        charts.grid(row=1, column=1, sticky="nsew")
        self.chart_canvases = []
        for _ in range(4):
            canvas = tk.Canvas(charts, bg=PANEL, height=100, highlightthickness=0)
            canvas.pack(fill="both", expand=True, pady=(0, 4))
            self.chart_canvases.append(canvas)
        ttk.Label(outer, text="Green: learner   •   Blue / Gold / Purple: opponents   •   Red: fruit",
                  foreground=MUTED).pack(anchor="w", pady=3)
        self.log = tk.StringVar(value="Logs and models will be saved under runs/local/.")
        ttk.Label(outer, textvariable=self.log, foreground=MUTED, wraplength=1100).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(250, self.poll)
        root.after(100, self.render_board)

    def choose_resume(self):
        path = filedialog.askopenfilename(filetypes=[("PPO checkpoint", "*.zip"), ("All files", "*")])
        if path:
            self.resume.set(path)

    def choose_opponents(self):
        self.opponents = filedialog.askopenfilenames(filetypes=[("PPO checkpoint", "*.zip")])
        self.opponent_label.configure(text=f"{len(self.opponents)} frozen" if self.opponents else "Random baseline")

    def start(self):
        if self.process is not None:
            return
        try:
            output = Path("runs/local") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            cmd = training_command(output, int(self.inputs["Steps"].get()),
                                   int(self.inputs["Seed"].get()), int(self.inputs["Envs"].get()),
                                   self.inputs["CNN widths"].get(), int(self.inputs["Dense"].get()),
                                   self.resume.get().strip(), self.opponents)
            if self.resume.get().strip() and not Path(self.resume.get().strip()).is_file():
                raise ValueError("Resume checkpoint does not exist")
            if any(not Path(p).is_file() for p in self.opponents):
                raise ValueError("Opponent checkpoint does not exist")
            output.mkdir(parents=True)
            with (output / "train.log").open("w", encoding="utf-8") as stream:
                self.process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
            self.directory = output
            self.data = self.replay = self.history_stamp = self.replay_stamp = None
            self.history = []
            self.frame_index = 0
            self.progress["value"] = 0
            self.metrics.set("Waiting for first training sample")
            self.status.set("Starting trainer…")
            self.log.set(str(output.resolve()))
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot start", str(exc))

    def stop(self):
        if self.process is not None:
            (self.directory / "stop.request").touch()
            self.status.set("Stop requested — finishing the current PPO update")
            self.stop_button.configure(state="disabled")

    def close(self):
        if self.process is not None:
            if messagebox.askyesno("Training active", "Request a safe stop? The window stays open until saving finishes."):
                self.stop()
            return
        self.root.destroy()

    def poll(self):
        try:
            if self.directory:
                data = read_json(self.directory / "live.json")
                if data:
                    self.data = data
                    steps = data["steps"]-data["initial_steps"]
                    self.progress["value"] = min(100, 100*steps/data["target_steps"])
                    rate = data["win_rate"]
                    reward = data["mean_reward"]
                    self.metrics.set(
                        f"Steps {steps:,} / {data['target_steps']:,}  |  "
                        f"Updated {data['completed_steps']:,}  |  "
                        f"{data['steps_per_second']:,.0f} steps/s  |  "
                        f"Matches {data['episodes']:,}  |  "
                        f"Win (last {data['window']}) {rate:.1%}  |  Reward {reward:+.2f}"
                        if rate is not None else f"Steps {steps:,}  |  waiting for completed matches")
                    if self.process and not (self.directory/"stop.request").exists():
                        self.status.set(f"Training  •  {data['parameters']:,} parameters  •  {data['elapsed_seconds']:.0f}s")
                replay = read_json(self.directory / "replay.json")
                if replay and replay["step"] != self.replay_stamp and (not self.replay or self.frame_index == 0 or self.mode.get() == "live"):
                    self.replay = replay["frames"]
                    self.replay_stamp = replay["step"]
                    self.frame_index = 0
                path = self.directory / "history.csv"
                if path.exists():
                    stamp = path.stat().st_mtime_ns
                    if stamp != self.history_stamp:
                        with path.open(encoding="utf-8", newline="") as stream:
                            self.history = list(deque(csv.DictReader(stream), maxlen=600))
                        self.history_stamp = stamp
                self.draw_charts()
            if self.process is not None and self.process.poll() is not None:
                code = self.process.returncode
                self.process = None
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if code == 0 and (self.directory / "model.zip").is_file():
                    stopped = (self.directory / "stop.request").exists()
                    self.status.set("Stopped safely — model saved" if stopped else "Training completed — model saved")
                    self.resume.set(str(self.directory / "model.zip"))
                else:
                    self.status.set(f"Training failed (exit {code}) — see train.log; checkpoints may be recoverable")
                self.log.set(str(self.directory.resolve()))
        finally:
            self.root.after(250, self.poll)

    def render_board(self):
        board = self.data.get("board") if self.data else None
        if self.mode.get() == "replay" and self.replay:
            board = self.replay[self.frame_index]
            self.frame_index = (self.frame_index+1) % len(self.replay)
        canvas = self.board
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if not board:
            canvas.create_text(w/2, h/2, text="Waiting for a training match", fill=MUTED)
        else:
            n = board["size"]
            cell = max(1, min((w-20)/n, (h-50)/n))
            ox, oy = (w-n*cell)/2, 30
            canvas.create_text(w/2, 15, text=f"Environment 1  •  Turn {board['turn']}  •  "
                               f"{'Replay' if self.mode.get() == 'replay' and self.replay else 'Live sample'}", fill=TEXT)
            for y in range(n):
                for x in range(n):
                    a, b = ox+x*cell, oy+y*cell
                    canvas.create_rectangle(a+1,b+1,a+cell-1,b+cell-1,fill="#253342",outline="")
            for x, y in board["food"]:
                a,b=ox+x*cell,oy+y*cell
                canvas.create_oval(a+cell*.2,b+cell*.2,a+cell*.8,b+cell*.8,fill="#f56b68",outline="")
            for i, snake in enumerate(board["snakes"]):
                if not snake["alive"]:
                    continue
                for j,(x,y) in enumerate(snake["body"]):
                    if 0 <= x < n and 0 <= y < n:
                        a,b=ox+x*cell,oy+y*cell
                        canvas.create_rectangle(a+2,b+2,a+cell-2,b+cell-2,fill=COLORS[i],outline="#ffffff" if j==0 else "",width=2)
            canvas.create_text(w/2,min(h-10,oy+n*cell+12),
                text="   ".join(f"{i+1}: {len(s['body'])} | HP {s['health']}" if s["alive"] else f"{i+1}: dead" for i,s in enumerate(board["snakes"])),
                fill=MUTED, font=("TkDefaultFont",9))
        self.root.after(max(30,int(1000/self.speed.get())) if self.mode.get()=="replay" else 250, self.render_board)

    def draw_charts(self):
        specs = [("Win / death rate · last 100 matches", [("win_rate", COLORS[0]), ("death_rate", "#f56b68")], (0,1)),
                 ("Mean reward · last 100", [("mean_reward", COLORS[1])], None),
                 ("Mean turns · last 100", [("mean_turns", COLORS[2])], None),
                 ("Agent steps / second", [("steps_per_second", COLORS[3])], None)]
        for canvas,(title,series,bounds) in zip(self.chart_canvases,specs):
            canvas.delete("all")
            w,h=canvas.winfo_width(),canvas.winfo_height()
            canvas.create_text(10,10,anchor="nw",text=title,fill=TEXT)
            values=[]
            for key,color in series:
                points=[]
                for row in self.history:
                    try:
                        points.append((float(row["steps"]),float(row[key])))
                    except (ValueError,TypeError,KeyError):
                        continue
                values.append((points,color))
            all_points=[p for points,_ in values for p in points]
            if not all_points or w<80 or h<65:
                continue
            xmin,xmax=min(p[0] for p in all_points),max(p[0] for p in all_points)
            ymin,ymax=bounds or (min(0,min(p[1] for p in all_points)),max(p[1] for p in all_points))
            if ymin==ymax: ymax=ymin+1
            left,right,top,bottom=55,w-12,33,h-21
            for y in (ymin,(ymin+ymax)/2,ymax):
                yy=bottom-(y-ymin)/(ymax-ymin)*(bottom-top)
                canvas.create_line(left,yy,right,yy,fill="#334253")
                canvas.create_text(left-5,yy,anchor="e",text=f"{y:.2g}",fill=MUTED)
            for points,color in values:
                coords=[]
                for x,y in points:
                    coords.extend((left+(x-xmin)/max(1,xmax-xmin)*(right-left),bottom-(y-ymin)/(ymax-ymin)*(bottom-top)))
                if len(coords)>=4:
                    canvas.create_line(*coords,fill=color,width=2)
                elif coords:
                    x,y=coords
                    canvas.create_oval(x-2,y-2,x+2,y+2,fill=color,outline="")
            canvas.create_text(left,bottom+9,anchor="w",text=f"{xmin:,.0f}",fill=MUTED)
            canvas.create_text(right,bottom+9,anchor="e",text=f"{xmax:,.0f} steps",fill=MUTED)


def main():
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
