"""Desktop dashboard. Launch with python -m neural_snake.dashboard."""
from collections import deque
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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


def training_command(output, matches, seed, players, channels, features, resume="", opponents=(), validation=(), rounds=20):
    widths = [int(x) for x in channels.split()]
    if (matches < 0 or not 0 <= seed <= 2**31-1 or players not in (2,4)
            or not 1 <= len(widths) <= 8 or any(not 1 <= x <= 256 for x in widths)
            or not 1 <= features <= 512 or not 1 <= rounds <= 1000):
        raise ValueError("Invalid match configuration")
    from .rotation import validate_pools
    validate_pools(opponents, validation, players-1)
    cmd = [sys.executable, "-u", "-m", "neural_snake.match_train",
           "--matches", str(matches), "--seed", str(seed), "--players", str(players),
           "--channels", *map(str, widths), "--features", str(features),
           "--validation-rounds", str(rounds), "--output", str(output)]
    if resume:
        cmd.extend(("--resume", resume))
    for path in opponents:
        cmd.extend(("--opponent", path))
    for path in validation:
        cmd.extend(("--validation", path))
    return cmd


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.directory = None
        self.workspace = tempfile.TemporaryDirectory(prefix="neural-snake-")
        self.exported = False
        self.opponents = ()
        self.validation = ()
        from .opponents import load_catalogue, CATALOGUE
        try:
            self.catalogue = load_catalogue()
        except (OSError, ValueError) as exc:
            messagebox.showerror('Opponent catalogue', str(exc))
            self.catalogue = [dict(slug=s, name=n, strategy=t, role=r, url='') for s,n,t,r in CATALOGUE]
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
            ("Matches (0=unlimited)", "1000", 12), ("Seed", "42", 8), ("Validation rounds", "20", 8),
            ("CNN widths", "16 16", 12), ("Dense", "32", 7)]):
            ttk.Label(controls, text=name).grid(row=0, column=col, sticky="w", padx=3)
            variable = tk.StringVar(value=value)
            ttk.Entry(controls, textvariable=variable, width=width).grid(row=1, column=col, padx=3, sticky="ew")
            self.inputs[name] = variable
        self.players = tk.StringVar(value="1x1")
        ttk.Label(controls, text="Mode").grid(row=0, column=5)
        ttk.Combobox(controls, textvariable=self.players, values=("1x1","4-player battle royale"), state="readonly", width=22).grid(row=1,column=5,padx=3)
        self.start_button = ttk.Button(controls, text="Start training", command=self.start)
        self.start_button.grid(row=1, column=6, padx=5)
        self.stop_button = ttk.Button(controls, text="Stop & save", command=self.stop, state="disabled")
        self.stop_button.grid(row=1, column=7, padx=5)
        self.resume = tk.StringVar()
        paths = ttk.Frame(outer)
        paths.pack(fill="x", pady=4)
        ttk.Label(paths, text="Resume model").pack(side="left")
        ttk.Entry(paths, textvariable=self.resume).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(paths, text="Browse", command=self.choose_resume).pack(side="left")
        ttk.Button(paths, text="Import training ZIPs", command=self.choose_opponents).pack(side="left", padx=5)
        self.opponent_label = ttk.Label(paths, text="0 training")
        self.opponent_label.pack(side="left")
        ttk.Button(paths, text="Import validation ZIPs", command=self.choose_validation).pack(side="left", padx=5)
        self.validation_label = ttk.Label(paths, text="0 validation")
        self.validation_label.pack(side="left")
        ttk.Button(outer, text="Opponent library…", command=self.edit_catalogue).pack(anchor="w", pady=4)
        self.library_status = tk.StringVar()
        ttk.Label(outer, textvariable=self.library_status, foreground=MUTED).pack(anchor="w")
        self.refresh_library()
        self.detail = tk.StringVar(value="Select distinct training and validation checkpoints.")
        ttk.Label(outer, textvariable=self.detail, foreground=MUTED, wraplength=1100).pack(anchor="w")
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
        storage = ttk.Frame(outer)
        storage.pack(fill="x")
        self.export_button = ttk.Button(storage, text="Export model…", command=self.export_model, state="disabled")
        self.export_button.pack(side="right")
        self.log = tk.StringVar(value="Temporary storage — export your model before closing or restarting.")
        ttk.Label(storage, textvariable=self.log, foreground=MUTED, wraplength=850).pack(side="left", fill="x", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(250, self.poll)
        root.after(100, self.render_board)

    def refresh_library(self):
        from .opponents import catalogue_refs
        n = len(catalogue_refs(self.catalogue, "training")) + len(self.opponents)
        v = len(catalogue_refs(self.catalogue, "validation")) + len(self.validation)
        self.library_status.set(f"Selected: {n} training / {v} validation (configured endpoints and imported checkpoints)")

    def edit_catalogue(self):
        from .opponents import save_catalogue
        window = tk.Toplevel(self.root)
        window.title("Opponent library — local Battlesnake services")
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window, text="Start bots with Snake Zoo, then enter their local URLs. Blank URLs are inactive.").grid(row=0,column=0,columnspan=4,padx=10,pady=10,sticky="w")
        for col, name in enumerate(("Opponent", "Strategy", "Pool", "Local URL")):
            ttk.Label(window, text=name).grid(row=1,column=col,sticky="w",padx=6)
        entries = []
        for i,row in enumerate(self.catalogue,2):
            role = tk.StringVar(value=row["role"])
            url = tk.StringVar(value=row["url"])
            ttk.Label(window,text=row["name"]).grid(row=i,column=0,sticky="w",padx=6,pady=3)
            ttk.Label(window,text=row["strategy"]).grid(row=i,column=1,sticky="w",padx=6)
            ttk.Combobox(window,textvariable=role,values=("training","validation","off"),state="readonly",width=12).grid(row=i,column=2,padx=6)
            ttk.Entry(window,textvariable=url,width=40).grid(row=i,column=3,padx=6)
            entries.append((row,role,url))
        def save():
            rows = [{**row,"role":role.get(),"url":url.get().strip()} for row,role,url in entries]
            try:
                save_catalogue(rows)
            except (OSError,ValueError) as exc:
                messagebox.showerror("Invalid settings",str(exc),parent=window)
                return
            self.catalogue = rows
            self.refresh_library()
            window.destroy()
        ttk.Button(window,text="Save selection",command=save).grid(row=len(entries)+2,column=3,pady=10)

    def choose_resume(self):
        path = filedialog.askopenfilename(filetypes=[("PPO checkpoint", "*.zip"), ("All files", "*")])
        if path:
            self.resume.set(path)

    def choose_opponents(self):
        self.opponents = filedialog.askopenfilenames(filetypes=[("PPO checkpoint", "*.zip")])
        self.opponent_label.configure(text=f"{len(self.opponents)} training")
        self.refresh_library()

    def choose_validation(self):
        self.validation = filedialog.askopenfilenames(filetypes=[("PPO checkpoint", "*.zip")])
        self.validation_label.configure(text=f"{len(self.validation)} validation")
        self.refresh_library()

    def has_checkpoint(self):
        return self.directory is not None and (
            (self.directory / "model.zip").is_file() or
            any((self.directory / "checkpoints").glob("ppo_*_steps.zip")))

    def confirm_unsaved(self):
        if self.has_checkpoint() and not self.exported:
            return messagebox.askyesno(
                "Unexported model",
                "The current model is only in temporary storage. Continue without exporting it?")
        return True

    def export_model(self):
        if self.process is not None or not self.has_checkpoint():
            return
        from .checkpoint import recover, export_checkpoint
        destination = filedialog.asksaveasfilename(
            title="Export model to permanent storage",
            initialdir=str(Path.home()), initialfile="neural-snake-model.zip",
            defaultextension=".zip", filetypes=[("PPO model", "*.zip")])
        if not destination:
            return
        try:
            source = recover(self.directory)
            saved = export_checkpoint(source, Path(destination))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Export failed", str(exc))
            return
        self.exported = True
        self.resume.set(str(saved))
        self.log.set(f"Exported to {saved}")
        messagebox.showinfo("Model exported", f"Saved to:\n{saved}")

    def start(self):
        if self.process is not None or not self.confirm_unsaved():
            return
        try:
            output = Path(tempfile.mkdtemp(prefix="run-", dir=self.workspace.name))
            from .opponents import catalogue_refs
            training = catalogue_refs(self.catalogue, "training") + self.opponents
            validation = catalogue_refs(self.catalogue, "validation") + self.validation
            cmd = training_command(output, int(self.inputs["Matches (0=unlimited)"].get()),
                                   int(self.inputs["Seed"].get()), 2 if self.players.get()=="1x1" else 4,
                                   self.inputs["CNN widths"].get(), int(self.inputs["Dense"].get()),
                                   self.resume.get().strip(), training, validation,
                                   int(self.inputs["Validation rounds"].get()))
            if self.resume.get().strip() and not Path(self.resume.get().strip()).is_file():
                raise ValueError("Resume checkpoint does not exist")
            if any(not Path(p).is_file() for p in self.opponents):
                raise ValueError("Opponent checkpoint does not exist")
            with (output / "train.log").open("w", encoding="utf-8") as stream:
                self.process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
            self.directory = output
            self.exported = False
            self.export_button.configure(state="disabled")
            self.data = self.replay = self.history_stamp = self.replay_stamp = None
            self.history = []
            self.frame_index = 0
            self.progress["value"] = 0
            self.metrics.set("Waiting for first training sample")
            self.status.set("Starting trainer…")
            self.log.set(f"Temporary run: {output.resolve()} — export before closing.")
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
        if self.confirm_unsaved():
            self.workspace.cleanup()
            self.root.destroy()

    def poll(self):
        try:
            if self.directory:
                data = read_json(self.directory / "live.json")
                if data:
                    self.data = data
                    steps = data["steps"]-data["initial_steps"]
                    limit = data.get("match_limit")
                    self.progress["value"] = min(100, 100*data["episodes"]/limit) if limit else 100*data.get("covered",0)/max(1,data.get("opponent_count",1))
                    self.detail.set(f"Coverage {data.get('covered',0)}/{data.get('opponent_count',0)}  |  Consecutive wins {data.get('streak',0)}  |  Current opponents: {data.get('lineup','')}")
                    validation = read_json(self.directory/"validation.json")
                    if validation:
                        reason = {"match_limit": "Match cap reached", "all_opponents_beaten": "All training opponents beaten consecutively"}.get(data.get("stop_reason"), "Training ended")
                        from .opponents import opponent_name
                        breakdown = "  |  ".join(f"{opponent_name(p)}: {r['wins']}/{r['games']}" for p,r in validation["by_opponent"].items())
                        self.detail.set(f"{reason}  •  Validation {validation['completed']}/{validation['total']} matches  |  Wins {validation['wins']}\n{breakdown}")
                        self.progress["value"] = 100*validation["completed"]/validation["total"]
                    rate = data["win_rate"]
                    reward = data["mean_reward"]
                    self.metrics.set(
                        f"Matches {data['episodes']:,} / {limit or 'unlimited'}  |  Steps {steps:,}  |  "
                        f"Updated {data['completed_steps']:,}  |  "
                        f"{data['steps_per_second']:,.0f} steps/s  |  "
                        f"Matches {data['episodes']:,}  |  "
                        f"Win (last {data['window']}) {rate:.1%}  |  Reward {reward:+.2f}"
                        if rate is not None else f"Steps {steps:,}  |  waiting for completed matches")
                    if data.get("status") == "validating" and not validation:
                        reason = {"match_limit": "Match cap reached", "all_opponents_beaten": "All training opponents beaten consecutively"}.get(data.get("stop_reason"), "Training ended")
                        self.detail.set(reason + " — starting held-out validation")
                    if self.process and not (self.directory/"stop.request").exists():
                        self.status.set(f"{data['status'].capitalize()}  •  {data['parameters']:,} parameters  •  {data['elapsed_seconds']:.0f}s")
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
                    self.status.set("Stopped safely — model saved" if stopped else "Training and validation completed — model saved")
                    if self.data and self.data.get("status") == "validation_interrupted":
                        self.status.set("Validation interrupted — model saved")
                    self.resume.set(str(self.directory / "model.zip"))
                else:
                    self.status.set(f"Training failed (exit {code}) — see train.log; checkpoints may be recoverable")
                self.export_button.configure(state="normal" if self.has_checkpoint() else "disabled")
                self.log.set(f"Temporary run: {self.directory.resolve()} — export before closing.")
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
                text="   ".join(f"{i+1}: {len(s['body'])} | HP {s['health']}" if s["alive"] else f"{i+1}: dead" for i,s in enumerate(board["snakes"]) if s["body"]),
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
