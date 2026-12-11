"""Lightweight population-first desktop interface; training runs out of process."""
import csv
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BG = "#0d141d"
PANEL = "#172332"
GRID = "#233345"
TEXT = "#e8f0f7"
MUTED = "#9baec0"
ACCENT = "#52d8a0"
COLORS = ("#52d8a0","#60a5fa","#f5c76b","#c4a0ff","#f28db1","#5ed6e4","#f59f72","#a9c86f")
PHASES = ("qualification","self_play","verification","validation","completed")
PHASE_NAMES = ("Qualificação","Self-Play","Verificação","Validação","Concluído")
STATUS_NAMES = {"pending":"Aguardando","training":"Treinando","qualified":"Qualificado",
                "manual_stop":"Interrompido","match_limit":"Não qualificado"}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def population_command(output, players, opponents, validation, seed):
    """The desktop always runs the natural population stopping conditions."""
    if players not in (2,4) or not 0<=seed<2**31-8:
        raise ValueError("Configuração inválida")
    from .rotation import validate_pools
    validate_pools(opponents,validation,players-1)
    cmd=[sys.executable,"-u","-m","neural_snake.population","--players",str(players),
         "--matches","0","--seed",str(seed),"--output",str(output)]
    for flag, refs in (("--opponent",opponents),("--validation",validation)):
        for ref in refs:
            cmd.extend((flag,str(ref)))
    return cmd


def recent_occupancy(path, limit=600):
    """Read only a bounded tail of the append-only CSV, never its whole history."""
    with path.open("rb") as stream:
        header=stream.readline(4096).decode("utf-8")
        start=stream.tell()
        stream.seek(0,2)
        end=stream.tell()
        offset=max(start,end-128*1024)
        stream.seek(offset)
        if offset>start:
            stream.readline()
        raw=stream.read(128*1024)
    lines=raw.decode("utf-8",errors="replace").splitlines()
    if raw and not raw.endswith(b"\n"):
        lines=lines[:-1]
    points=[]
    for row in csv.DictReader([header,*lines[-limit:]]):
        try:
            value=float(row["occupancy"])
            if 0<=value<=1:
                points.append(value)
        except (KeyError,TypeError,ValueError):
            continue
    return points


def phase_progress(data, reports):
    """Local phase progress; never claim a percentage of total convergence."""
    phase=data["phase"]
    agents=data["agents"]
    qualified=sum(a["status"]=="qualified" for a in agents)
    if phase=="qualification":
        return qualified,len(agents),"Modelos qualificados"
    if phase=="verification":
        v=data.get("verification") or {}
        return v.get("passed",0),v.get("total",0),"Empates integrais verificados"
    if phase=="validation":
        return sum(bool(r.get("complete")) for r in reports.values()),len(agents),"Modelos validados"
    if phase=="self_play":
        return data["round"],data["rounds"],"Rodada do ciclo atual"
    if phase=="completed":
        return len(agents),len(agents),"População concluída"
    return 0,0,"Treinamento interrompido"


class Dashboard:
    def __init__(self, root):
        self.root=root
        self.process=None
        self.directory=None
        self.population_data=None
        self.reports={}
        self.occupancy=[]
        self.stamps={}
        self.workspace=tempfile.TemporaryDirectory(prefix="neural-snake-")
        self.exported=False
        self.opponents=()
        self.validation=()
        self.poll_id=None
        self.last_phase=None
        self.last_sizes=None
        from .opponents import load_catalogue, CATALOGUE
        try:
            self.catalogue=load_catalogue()
        except (OSError,ValueError) as exc:
            messagebox.showerror("Biblioteca de adversários",str(exc))
            self.catalogue=[dict(slug=s,name=n,strategy=t,role=r,url="auto") for s,n,t,r in CATALOGUE]
        root.title("Neural Snake | Population Lab")
        root.geometry("1260x820")
        root.minsize(960,680)
        root.configure(bg=BG)
        style=ttk.Style(root)
        style.theme_use("clam")
        style.configure(".",background=BG,foreground=TEXT,font=("TkDefaultFont",10))
        style.configure("TButton",background=PANEL,foreground=TEXT,padding=(12,8),borderwidth=0)
        style.map("TButton",background=[("active",GRID)],foreground=[("disabled",MUTED)])
        style.configure("Accent.TButton",background=ACCENT,foreground=BG,font=("TkDefaultFont",10,"bold"))
        style.map("Accent.TButton",background=[("disabled",GRID),("active","#81e9b9")])
        style.configure("TCombobox",fieldbackground=PANEL,foreground=TEXT,arrowcolor=TEXT,padding=5)
        style.map("TCombobox",fieldbackground=[("readonly",PANEL)],foreground=[("readonly",TEXT)])
        style.configure("TEntry",fieldbackground=PANEL,foreground=TEXT)
        style.configure("Horizontal.TProgressbar",troughcolor=GRID,background=ACCENT,borderwidth=0,lightcolor=ACCENT,darkcolor=ACCENT)
        style.configure("Treeview",background=PANEL,fieldbackground=PANEL,foreground=TEXT,rowheight=29,borderwidth=0)
        style.configure("Treeview.Heading",background=GRID,foreground=MUTED,font=("TkDefaultFont",9,"bold"))
        style.map("Treeview",background=[("selected",GRID)])
        outer=ttk.Frame(root,padding=16)
        outer.pack(fill="both",expand=True)
        header=ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header,text="NEURAL SNAKE",font=("TkDefaultFont",20,"bold"),foreground=ACCENT).pack(side="left")
        ttk.Label(header,text="  /  Population Lab",foreground=MUTED,font=("TkDefaultFont",11)).pack(side="left")
        self.export_button=ttk.Button(header,text="Exportar modelos",command=self.export_model,state="disabled")
        self.export_button.pack(side="right")
        self.stop_button=ttk.Button(header,text="Parar e salvar",command=self.stop,state="disabled")
        self.stop_button.pack(side="right",padx=6)
        self.start_button=ttk.Button(header,text="Iniciar treinamento",command=self.start,style="Accent.TButton")
        self.start_button.pack(side="right",padx=6)
        controls=ttk.Frame(outer)
        controls.pack(fill="x",pady=(12,8))
        self.players=tk.StringVar(value="1x1")
        self.mode_select=ttk.Combobox(controls,textvariable=self.players,values=("1x1","Battle Royale"),state="readonly",width=16)
        self.mode_select.pack(side="left")
        self.mode_select.bind("<<ComboboxSelected>>",lambda event:self.refresh_idle())
        self.library_button=ttk.Button(controls,text="Adversários",command=self.edit_catalogue)
        self.library_button.pack(side="left",padx=8)
        self.library_status=tk.StringVar()
        ttk.Label(controls,textvariable=self.library_status,foreground=MUTED).pack(side="left")
        ttk.Button(controls,text="Logs",command=self.show_log).pack(side="right")
        self.phase_labels=[]
        strip=ttk.Frame(outer)
        strip.pack(fill="x",pady=(0,8))
        for i,name in enumerate(PHASE_NAMES):
            strip.columnconfigure(i,weight=1,uniform="phase")
            label=tk.Label(strip,text=f"{i+1:02d}  {name}",bg=PANEL,fg=MUTED,
                           font=("TkDefaultFont",10,"bold"),padx=8,pady=11,anchor="w")
            label.grid(row=0,column=i,sticky="ew",padx=(0,4))
            self.phase_labels.append(label)
        self.status=tk.StringVar(value="Pronto para iniciar")
        self.detail=tk.StringVar()
        ttk.Label(outer,textvariable=self.status,font=("TkDefaultFont",13,"bold")).pack(anchor="w")
        ttk.Label(outer,textvariable=self.detail,foreground=MUTED,wraplength=1120).pack(anchor="w",pady=(3,5))
        self.progress=ttk.Progressbar(outer,maximum=100)
        self.progress.pack(fill="x",pady=(0,10))

        summary=ttk.Frame(outer)
        summary.pack(fill="x",pady=(0,10))
        self.metrics={}
        for i,(key,title) in enumerate((("qualified","Qualificados"),("matches","Partidas de treino"),("cycle","Ciclos"),("elapsed","Tempo ativo"))):
            summary.columnconfigure(i,weight=1,uniform="metric")
            card=tk.Frame(summary,bg=PANEL,padx=12,pady=9)
            card.grid(row=0,column=i,sticky="ew",padx=(0,6))
            tk.Label(card,text=title,bg=PANEL,fg=MUTED,anchor="w").pack(fill="x")
            var=tk.StringVar(value="—")
            tk.Label(card,textvariable=var,bg=PANEL,fg=TEXT,font=("TkDefaultFont",17,"bold"),anchor="w").pack(fill="x")
            self.metrics[key]=var
        content=ttk.Frame(outer)
        content.pack(fill="both",expand=True)
        content.columnconfigure(0,weight=3,uniform="main")
        content.columnconfigure(1,weight=2,uniform="main")
        content.rowconfigure(0,weight=1)
        left=ttk.Frame(content)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,10))
        ttk.Label(left,text="ARENAS  /  amostragem ao vivo",foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(0,5))
        self.board=tk.Canvas(left,bg=PANEL,highlightthickness=0)
        self.board.pack(fill="both",expand=True)
        right=ttk.Frame(content)
        right.grid(row=0,column=1,sticky="nsew")
        ttk.Label(right,text="POPULAÇÃO",foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(0,5))
        self.table=ttk.Treeview(right,columns=("model","coverage","wins","draws","validation"),show="headings",height=4,selectmode="none")
        for key,label,width in (("model","Rede",48),("coverage","Qualificação",110),("wins","Vitórias",70),("draws","Integrais",70),("validation","Validação",75)):
            self.table.heading(key,text=label)
            self.table.column(key,width=width,minwidth=42,anchor="center",stretch=True)
        self.table.pack(fill="x")
        for i,color in enumerate(COLORS):
            self.table.tag_configure(str(i),foreground=color)
        ttk.Label(right,text="OCUPAÇÃO  /  últimas partidas",foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(13,5))
        self.chart=tk.Canvas(right,bg=PANEL,highlightthickness=0,height=150)
        self.chart.pack(fill="both",expand=True)
        self.log=tk.StringVar(value="Os modelos ficam temporários até a exportação.")
        ttk.Label(outer,textvariable=self.log,foreground=MUTED,wraplength=1150).pack(anchor="w",pady=(8,0))
        self.refresh_library()
        self.refresh_idle()
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.poll_id=root.after(500,self.poll)

    def refresh_library(self):
        from .opponents import catalogue_refs
        n=len(catalogue_refs(self.catalogue,"training"))+len(self.opponents)
        v=len(catalogue_refs(self.catalogue,"validation"))+len(self.validation)
        self.library_status.set(f"{n} treino  •  {v} validação")

    def refresh_idle(self):
        if self.process is not None or self.population_data:
            return
        count=4 if self.players.get()=="1x1" else 8
        self.detail.set(f"{count} redes independentes • sem limite de treinamento • conclusão por convergência")
        self.metrics["qualified"].set(f"0 / {count}")
        self.update_table([dict(name=chr(65+i),status="pending",covered=0,self_matches=0) for i in range(count)],0)
        self.last_sizes=None

    def edit_catalogue(self):
        from .opponents import save_catalogue
        if self.process is not None:
            return
        window = tk.Toplevel(self.root)
        window.title("Biblioteca de adversários")
        window.configure(bg=BG)
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window, text="auto inicia o algoritmo automaticamente. URL local usa um servidor existente. Vazio = inativo.").grid(row=0,column=0,columnspan=4,padx=10,pady=10,sticky="w")
        for col, name in enumerate(("Adversário", "Estratégia", "Grupo", "Auto / URL local")):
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
        def use_auto():
            for _,role,url in entries:
                if role.get()!="off":
                    url.set("auto")
        ttk.Button(window,text="Inicialização automática",command=use_auto).grid(row=len(entries)+2,column=0,columnspan=2,pady=10)
        def import_zip(role):
            paths=filedialog.askopenfilenames(parent=window,filetypes=[("PPO checkpoint","*.zip")])
            if paths:
                if role=="training":
                    self.opponents=paths
                else:
                    self.validation=paths
                self.refresh_library()
                imported.set(f"{len(self.opponents)} ZIPs de treino / {len(self.validation)} de validação")
        imported=tk.StringVar(value=f"{len(self.opponents)} ZIPs de treino / {len(self.validation)} de validação")
        ttk.Label(window,textvariable=imported).grid(row=len(entries)+3,column=0,columnspan=4,sticky="w",padx=6)
        ttk.Button(window,text="Importar ZIPs de treino",command=lambda:import_zip("training")).grid(row=len(entries)+4,column=0,columnspan=2,pady=6)
        ttk.Button(window,text="Importar ZIPs de validação",command=lambda:import_zip("validation")).grid(row=len(entries)+4,column=2,columnspan=2,pady=6)
        ttk.Button(window,text="Salvar seleção",command=save).grid(row=len(entries)+2,column=3,pady=10)


    def has_checkpoint(self):
        return self.directory is not None and any(self.directory.glob("model_[A-H].zip"))

    def confirm_unsaved(self):
        return (not self.has_checkpoint() or self.exported or
                messagebox.askyesno("Modelos não exportados","Os modelos atuais estão apenas no armazenamento temporário. Descartar?"))

    def export_model(self):
        if self.process is None and self.has_checkpoint():
            self.export_members(sorted(self.directory.glob("model_[A-H].zip")))

    def export_members(self, members):
        from .checkpoint import export_checkpoint, export_population, population_checkpoint
        window = tk.Toplevel(self.root)
        window.title("Exportar população")
        window.configure(bg=BG)
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window,text="Exporte a população completa ou uma rede individual.").pack(padx=12,pady=8)
        choice = tk.StringVar(value="Todos os modelos")
        ttk.Combobox(window,textvariable=choice,values=["Todos os modelos", *[p.name for p in members]],state="readonly").pack(padx=12,pady=6)
        def save():
            all_models = choice.get()=="Todos os modelos"
            name = "neural-snake-population.zip" if all_models else choice.get()
            destination = filedialog.asksaveasfilename(parent=window,title="Salvar em armazenamento permanente",
                initialdir=str(Path.home()),initialfile=name,defaultextension=".zip",
                filetypes=[("ZIP archive","*.zip")])
            if not destination:
                return
            try:
                saved = export_population(self.directory,destination) if all_models else export_checkpoint(population_checkpoint(self.directory,name),destination)
            except (OSError,ValueError) as exc:
                messagebox.showerror("Falha na exportação",str(exc),parent=window)
                return
            if all_models:
                self.exported = True
            self.log.set(f"Exportado para {saved}")
            window.destroy()
            messagebox.showinfo("Exportação concluída",str(saved))
        ttk.Button(window,text="Exportar",command=save).pack(padx=12,pady=10)


    def start(self):
        if self.process is not None or not self.confirm_unsaved():
            return
        output=None
        try:
            from .opponents import catalogue_refs
            training=catalogue_refs(self.catalogue,"training")+self.opponents
            validation=catalogue_refs(self.catalogue,"validation")+self.validation
            output=Path(tempfile.mkdtemp(prefix="run-",dir=self.workspace.name))
            players=2 if self.players.get()=="1x1" else 4
            cmd=population_command(output,players,training,validation,secrets.randbelow(2**31-8))
            with (output/"train.log").open("w",encoding="utf-8") as stream:
                proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        except (OSError,ValueError) as exc:
            if output:
                shutil.rmtree(output,ignore_errors=True)
            messagebox.showerror("Não foi possível iniciar",str(exc))
            return
        previous=self.directory
        self.process=proc
        self.directory=output
        if previous:
            shutil.rmtree(previous,ignore_errors=True)
        self.exported=False
        self.population_data=None
        self.reports={}
        self.occupancy=[]
        self.stamps={}
        self.last_phase=None
        self.last_sizes=None
        self.progress["value"]=0
        self.set_phase(None)
        self.update_table([dict(name=chr(65+i),status="pending",covered=0,self_matches=0) for i in range(players*2)],len(training))
        self.metrics["qualified"].set(f"0 / {players*2}")
        for key in ("matches","cycle","elapsed"):
            self.metrics[key].set("—")
        self.status.set("Preparando adversários")
        self.detail.set("Reutilizando instalações locais. A primeira compilação pode exigir downloads.")
        self.log.set(f"Sessão temporária: {output}")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.export_button.configure(state="disabled")
        self.library_button.configure(state="disabled")
        self.mode_select.configure(state="disabled")

    def stop(self):
        if self.process is not None:
            (self.directory/"stop.request").touch()
            self.status.set("Interrupção solicitada")
            self.detail.set("Finalizando a etapa segura atual e salvando os modelos.")
            self.stop_button.configure(state="disabled")

    def close(self):
        if self.process is not None:
            if messagebox.askyesno("Treinamento ativo","Solicitar parada segura? A janela permanece aberta até o salvamento."):
                self.stop()
            return
        if self.confirm_unsaved():
            if self.poll_id is not None:
                self.root.after_cancel(self.poll_id)
            self.workspace.cleanup()
            self.root.destroy()

    def show_log(self):
        if not self.directory:
            return
        path=self.directory/"train.log"
        try:
            with path.open("rb") as stream:
                stream.seek(0,2)
                stream.seek(max(0,stream.tell()-65536))
                content=stream.read(65536).decode("utf-8",errors="replace")
        except OSError as exc:
            content=str(exc)
        window=tk.Toplevel(self.root)
        window.title("Log da sessão · últimas 64 KiB")
        window.configure(bg=BG)
        window.geometry("850x480")
        box=tk.Text(window,bg=PANEL,fg=TEXT,wrap="word",font=("TkFixedFont",10))
        box.pack(fill="both",expand=True,padx=8,pady=8)
        box.insert("1.0",content)
        box.see("end")
        box.configure(state="disabled")

    def changed(self,name):
        path=self.directory/name
        try:
            stat=path.stat()
        except OSError:
            return False
        stamp=(stat.st_mtime_ns,stat.st_size)
        if self.stamps.get(name)==stamp:
            return False
        self.stamps[name]=stamp
        return True

    def poll(self):
        try:
            changed=False
            if self.directory:
                if self.changed("population.json"):
                    data=read_json(self.directory/"population.json")
                    if data:
                        self.population_data=data
                        changed=True
                if self.changed("validation.json"):
                    self.reports=read_json(self.directory/"validation.json") or {}
                    changed=True
                if self.changed("self_play.csv"):
                    self.occupancy=recent_occupancy(self.directory/"self_play.csv")
                    changed=True
                if changed and self.population_data:
                    self.update_population()
                if self.process is not None and self.process.poll() is not None:
                    code=self.process.wait()
                    self.process=None
                    stopped=(self.directory/"stop.request").exists()
                    completed=self.population_data and self.population_data["phase"]=="completed"
                    if code!=0:
                        self.status.set(f"Falha na execução ({code}) — consulte Logs")
                        self.detail.set("A execução terminou com erro. Os checkpoints válidos podem ser exportados.")
                    elif stopped:
                        self.status.set("Interrompido com segurança")
                        self.detail.set("Modelos salvos até o último ponto seguro, quando disponíveis.")
                    elif completed:
                        self.status.set("Treinamento e validação concluídos")
                        self.detail.set("A população atingiu a condição de convergência e concluiu a avaliação independente.")
                    else:
                        self.status.set("Execução encerrada — objetivo não confirmado")
                        self.detail.set("Consulte os logs e exporte os checkpoints disponíveis.")
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.library_button.configure(state="normal")
                    self.mode_select.configure(state="readonly")
                    self.export_button.configure(state="normal" if self.has_checkpoint() else "disabled")
                    self.log.set("Exporte os modelos antes de fechar ou iniciar outra sessão.")
            sizes=(self.board.winfo_width(),self.board.winfo_height(),self.chart.winfo_width(),self.chart.winfo_height())
            if changed or sizes!=self.last_sizes:
                self.last_sizes=sizes
                self.draw_arenas()
                self.draw_chart()
        except (OSError,ValueError,KeyError) as exc:
            self.log.set(f"Falha na leitura da telemetria: {exc}")
        finally:
            self.poll_id=self.root.after(500,self.poll)

    def set_phase(self,phase):
        if phase in PHASES:
            self.last_phase=phase
        current=PHASES.index(self.last_phase) if self.last_phase in PHASES else -1
        for i,label in enumerate(self.phase_labels):
            label.configure(bg=ACCENT if i==current else PANEL,fg=BG if i==current else ACCENT if i<current else MUTED)

    def update_population(self):
        data=self.population_data
        agents=data["agents"]
        phase=data["phase"]
        self.set_phase(phase)
        progress,total,label=phase_progress(data,self.reports)
        self.progress["value"]=100*progress/max(1,total)
        if self.process is not None and not (self.directory/"stop.request").exists():
            self.status.set(PHASE_NAMES[PHASES.index(phase)] if phase in PHASES else "Interrompido")
            self.detail.set(f"{label}: {progress}/{total}" if total else label)
            if data.get("active_agent"):
                self.detail.set(self.detail.get()+f"  •  Rede {data['active_agent']}")
        qualified=sum(a["status"]=="qualified" for a in agents)
        matches=sum(a["matches"] for a in agents)+sum(a["self_matches"] for a in agents)//data["players"]
        self.metrics["qualified"].set(f"{qualified} / {len(agents)}")
        self.metrics["matches"].set(f"{matches:,}")
        self.metrics["cycle"].set(str(data["cycle"]))
        seconds=int(data["elapsed_seconds"])
        self.metrics["elapsed"].set(f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        self.update_table(agents,data["opponent_count"])

    def update_table(self,agents,total):
        self.table.configure(height=len(agents))
        names={a["name"] for a in agents}
        for item in self.table.get_children():
            if item not in names:
                self.table.delete(item)
        for i,a in enumerate(agents):
            n=a.get("self_matches",0)
            report=self.reports.get(a["name"],{})
            validation=report.get("win_rate")
            coverage=("✓  "+f"{a['covered']}/{total}" if a["status"]=="qualified" else f"{a['covered']}/{total}") if total else STATUS_NAMES.get(a["status"],a["status"])
            vals=(a["name"],coverage,f"{a.get('wins',0)/n:.1%}" if n else "—",
                  f"{a.get('full_draws',0)/n:.1%}" if n else "—",
                  f"{validation:.1%}" if validation is not None else "—")
            if self.table.exists(a["name"]):
                self.table.item(a["name"],values=vals,tags=(str(i),))
            else:
                self.table.insert("","end",iid=a["name"],values=vals,tags=(str(i),))

    def draw_arenas(self):
        canvas=self.board
        canvas.delete("all")
        w,h=canvas.winfo_width(),canvas.winfo_height()
        data=self.population_data or {}
        active=[(i,a) for i,a in enumerate(data.get("arenas",[])) if a]
        if not active:
            canvas.create_text(w/2,h/2,text="Aguardando a primeira partida" if not data else "Aguardando arena",fill=MUTED)
            return
        horizontal=len(active)==2 and w>=h*1.15
        for j,(i,arena) in enumerate(active):
            bw=w/len(active) if horizontal else w
            bh=h if horizontal else h/len(active)
            x0=j*bw if horizontal else 0
            y0=0 if horizontal else j*bh
            board=arena["board"]
            n=board["size"]
            cell=max(1,min((bw-24)/n,(bh-64)/n))
            ox=x0+(bw-cell*n)/2
            oy=y0+36+max(0,(bh-64-cell*n)/2)
            group=arena["group"]
            title=f"Arena {i+1}  •  {' × '.join(group)}"
            canvas.create_text(x0+bw/2,y0+16,text=title,fill=TEXT,font=("TkDefaultFont",10,"bold"),width=max(1,bw-12))
            canvas.create_rectangle(ox,oy,ox+n*cell,oy+n*cell,fill=GRID,outline="")
            for k in range(1,n):
                canvas.create_line(ox+k*cell,oy,ox+k*cell,oy+n*cell,fill=PANEL)
                canvas.create_line(ox,oy+k*cell,ox+n*cell,oy+k*cell,fill=PANEL)
            for x,y in board["food"]:
                a,b=ox+x*cell,oy+y*cell
                canvas.create_oval(a+cell*.24,b+cell*.24,a+cell*.76,b+cell*.76,fill="#ff777e",outline="")
            for seat,snake in enumerate(board["snakes"]):
                if not snake["alive"]:
                    continue
                name=group[seat] if seat<len(group) else ""
                color=COLORS[ord(name)-65] if len(name)==1 and name in "ABCDEFGH" else COLORS[seat]
                for k,(x,y) in enumerate(snake["body"]):
                    if 0<=x<n and 0<=y<n:
                        a,b=ox+x*cell,oy+y*cell
                        pad=max(.2,cell*.08)
                        canvas.create_rectangle(a+pad,b+pad,a+cell-pad,b+cell-pad,fill=color,outline=TEXT if k==0 else "")
            canvas.create_text(x0+bw/2,y0+bh-13,text=f"Turno {board['turn']}  •  Ocupação {arena['occupancy']:.1%}",fill=MUTED)

    def draw_chart(self):
        c=self.chart
        c.delete("all")
        w,h=c.winfo_width(),c.winfo_height()
        if w<80 or h<60:
            return
        left,right,top,bottom=43,w-14,18,h-22
        for level in (0,.5,1):
            y=bottom-level*(bottom-top)
            options={"dash":(3,3)} if level==1 else {}
            c.create_line(left,y,right,y,fill=ACCENT if level==1 else GRID,**options)
            c.create_text(left-6,y,text=f"{level:.0%}",fill=MUTED,anchor="e")
        if not self.occupancy:
            c.create_text((left+right)/2,(top+bottom)/2,text="Self-Play ainda não iniciado",fill=MUTED)
            return
        points=[v for i,p in enumerate(self.occupancy) for v in
                (left+i*(right-left)/max(1,len(self.occupancy)-1),bottom-p*(bottom-top))]
        if len(points)>=4:
            c.create_line(*points,fill=ACCENT,width=2)
        else:
            x,y=points
            c.create_oval(x-3,y-3,x+3,y+3,fill=ACCENT,outline="")
        c.create_text(left,h-10,text=f"{len(self.occupancy)} partidas recentes",fill=MUTED,anchor="w")


def main():
    root=tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__=="__main__":
    main()
