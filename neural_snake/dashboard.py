"""Lightweight population-first desktop interface; training runs out of process."""
import csv
import json
import re
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .rewards import RewardConfig, DEFAULT_REWARDS, LEGACY_REWARDS

BG = "#0d141d"
PANEL = "#172332"
GRID = "#233345"
TEXT = "#e8f0f7"
MUTED = "#9baec0"
ACCENT = "#52d8a0"
COLORS = ("#52d8a0","#60a5fa","#f5c76b","#c4a0ff","#f28db1","#5ed6e4","#f59f72","#a9c86f")
PHASES = ("preparation","initialization","qualification","self_play","verification","pruning","validation","completed")
PHASE_NAMES = ("Adversários","Redes","Qualificação","Self-Play","Verificação","Poda","Validação","Concluído")
PRUNE_NAMES={"search":"Buscando menor arquitetura","calibration":"Medindo ativações reais","screen":"Triagem de candidatos","fine_tune":"Ajuste fino PPO","audit":"Comparação pareada","population_check":"Verificação da população","population_audit":"Auditoria coletiva","rollback":"Restaurando população","complete":"Concluída","restored":"Original restaurada"}
SETUP_NAMES = {"source":"Localizando código-fonte","build":"Preparando compilação / cache","launch":"Iniciando serviço","api":"Verificando API","preflight":"Testando partida","load":"Carregando checkpoint","ready":"Pronto"}
LOG_LIMIT = 32768
LOG_LINES = 240
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EVENT_NAMES = {"death":"Morte","win":"Vitória","fruit":"Fruta","full_board_draw":"Integral"}
EVENT_COLORS = {"death":"#ff777e","win":ACCENT,"fruit":"#f5c76b","full_board_draw":"#5ed6e4"}
EVENT_ORDER = ("death","win","full_board_draw","fruit")
STATUS_NAMES = {"pending":"Aguardando","queued":"Em rotação","training":"Treinando","qualified":"Qualificado",
                "manual_stop":"Interrompido","match_limit":"Não qualificado"}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def population_command(output, players, opponents, validation, seed, reward_path=None):
    """The desktop always runs the natural population stopping conditions."""
    if players not in (2,4) or not 0<=seed<2**31-8:
        raise ValueError("Configuração inválida")
    from .rotation import validate_pools
    validate_pools(opponents,validation,players-1)
    cmd=[sys.executable,"-u","-m","neural_snake.population","--players",str(players),
         "--matches","0","--seed",str(seed),"--output",str(output)]
    if reward_path is not None:
        cmd.extend(("--reward-config",str(reward_path)))
    for flag, refs in (("--opponent",opponents),("--validation",validation)):
        for ref in refs:
            cmd.extend((flag,str(ref)))
    return cmd


def experiment_command(output, opponents, seed, reward_path, steps=65536, suite="ddqn"):
    if not 256<=steps<=1048576 or steps%256 or suite not in ("ddqn","legacy"):
        raise ValueError("Orçamento inválido: múltiplo de 256 até 1.048.576")
    # Validate lightweight input in the UI; import learning code in the worker.
    from .opponents import parse_external
    if len(opponents)<2 or len(set(map(str,opponents)))!=len(opponents):
        raise ValueError("Selecione pelo menos dois adversários distintos de treino")
    if any((ext:=parse_external(ref)) and ext[1]!="auto" for ref in opponents):
        raise ValueError("O experimento exige adversários automáticos ou checkpoints locais")
    cmd=[sys.executable,"-u","-m","neural_snake.experiment","--seed",str(seed),"--output",str(output),
         "--reward-config",str(reward_path),"--suite",suite,"--steps",str(steps)]
    for ref in opponents:
        cmd.extend(("--opponent",str(ref)))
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


def read_log_chunk(path,offset,limit=LOG_LIMIT):
    """Read only new bytes, skip excessive backlog rather than freeze Tk."""
    with path.open("rb") as stream:
        stream.seek(0,2)
        end=stream.tell()
        if offset>end:
            offset=0
        start=max(offset,end-limit)
        stream.seek(start)
        raw=stream.read(limit)
        position=stream.tell()
    text=ANSI.sub("",raw.decode("utf-8",errors="replace")).replace("\r\n","\n").replace("\r","\n")
    if start>offset:
        text="[... logs anteriores omitidos no painel ...]\n"+text
    return position,text


def phase_progress(data, reports):
    """Actual phase milestones, not a prediction of remaining training time."""
    phase=data["phase"]
    agents=data["agents"]
    qualified=sum(a["status"]=="qualified" for a in agents)
    if phase in ("preparation","validation_setup"):
        setup=data.get("setup") or {}
        return setup.get("done",0),setup.get("total",0),"Etapas de preparação"
    if phase=="initialization":
        return data.get("initialized",0),len(agents),"Redes inicializadas e salvas"
    if phase=="experiment":
        return sum(a.get("steps",0) for a in agents),data["budget"]*len(agents),"Transições do experimento"
    if phase=="qualification":
        count=data.get("opponent_count",0)
        if count:
            covered=sum(count if a["status"]=="qualified" else min(count,a.get("covered",0)) for a in agents)
            return covered,count*len(agents),"Cobertura da qualificação"
        return qualified,len(agents),"Modelos qualificados"
    if phase=="verification":
        v=data.get("verification") or {}
        return v.get("passed",0),v.get("total",0),"Empates integrais verificados"
    if phase=="pruning":
        p=data.get("pruning") or {}
        return p.get("done",0)+int(p.get("stage") in ("complete","restored")),len(agents)+1,"Redes revisadas + verificação coletiva"
    if phase=="validation":
        progress=data.get("validation_progress") or {}
        if progress:
            return sum(r["done"] for r in progress.values()),sum(r["total"] for r in progress.values()),"Partidas de validação concluídas"
        return sum(bool(r.get("complete")) for r in reports.values()),len(agents),"Modelos validados"
    if phase=="self_play":
        if "cycle_integrals" in data:
            return data["cycle_integrals"],2*data["rounds"],"Empates integrais no ciclo atual"
        return data["round"],data["rounds"],"Rodada do ciclo atual"
    if phase=="completed":
        return len(agents),len(agents),"População concluída"
    return 0,0,"Treinamento interrompido"


def member_progress(data,agent):
    phase=data.get("phase")
    if phase=="preparation":
        return "Aguardando"
    if phase=="initialization":
        return "100% · pronta" if ord(agent["name"])-65<data.get("initialized",0) else "0% · aguardando"
    if data.get("experiment") and phase in ("experiment","completed","stopped"):
        return f"{agent.get('steps',0):,}/{data['budget']:,}"
    if phase=="qualification":
        count=data.get("opponent_count",0)
        done=count if agent["status"]=="qualified" else agent.get("covered",0)
        return f"{100*done/max(1,count):.0f}% · {done}/{count}"
    if phase=="self_play":
        done=agent.get("cycle_integrals",0)
        return f"{100*done/max(1,data['rounds']):.0f}% · integral"
    if phase=="pruning":
        status=agent.get("prune_status","pending")
        if status=="pending":
            return "Aguardando"
        if status=="unchanged":
            return "Sem redução"
        if status=="rolled_back":
            return "Restaurada"
        base=agent.get("prune_original_parameters",0)
        reduction=100*(1-agent.get("parameters",base)/base) if base else 0
        return f"−{reduction:.0f}% · "+("pronta" if status=="finished" else "poda")
    if phase in ("verification","validation_setup"):
        return "Qualificada"
    if phase=="validation":
        report=data.get("validation_progress",{}).get(agent["name"],{})
        return f"{100*report.get('done',0)/max(1,report.get('total',0)):.0f}% · avaliação"
    if phase=="completed":
        return "100% · concluída"
    return "Interrompida" if phase=="stopped" else "Aguardando"


def compact_count(value):
    if value<1000:
        return str(value)
    if value<1_000_000:
        return f"{value/1000:.1f}k"
    return f"{value/1_000_000:.1f}M"


def next_clip(events, seen):
    """Oldest unseen category first, preventing starvation by frequent events."""
    candidates=[clip for kind,clip in events.items() if clip["id"]>seen.get(kind,0)]
    return min(candidates,key=lambda clip:clip["id"]) if candidates else None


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
        self.log_offset=0
        self.highlight_data={}
        self.playbacks={}
        self.display_names=list("ABCD")
        self.last_phase=None
        self.last_sizes=None
        self.reward_config=DEFAULT_REWARDS
        self.reward_path=Path.home()/'.neural-snake'/'rewards.json'
        self.reward_load_error=None
        if self.reward_path.exists():
            try:
                self.reward_config=RewardConfig.load(self.reward_path)
            except (OSError,ValueError,TypeError) as exc:
                self.reward_load_error=str(exc)
        from .opponents import load_catalogue, CATALOGUE
        try:
            self.catalogue=load_catalogue()
        except (OSError,ValueError) as exc:
            messagebox.showerror("Biblioteca de adversários",str(exc))
            self.catalogue=[dict(slug=s,name=n,strategy=t,role=r,url="auto") for s,n,t,r in CATALOGUE]
        root.title("Neural Snake | Population Lab")
        root.geometry("1360x900")
        root.minsize(1020,760)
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
        self.mode_select=ttk.Combobox(controls,textvariable=self.players,values=("1x1","Battle Royale","Experimento 1x1","Experimento PPO 1x1"),state="readonly",width=22)
        self.mode_select.pack(side="left")
        self.mode_select.bind("<<ComboboxSelected>>",lambda event:self.refresh_idle())
        self.experiment_steps=tk.StringVar(value="65536")
        ttk.Label(controls,text="Passos/rede").pack(side="left",padx=(8,2))
        self.budget_select=ttk.Combobox(controls,textvariable=self.experiment_steps,values=("65536","131072","262144","524288","1048576"),width=9,state="readonly")
        self.budget_select.pack(side="left")
        self.library_button=ttk.Button(controls,text="Adversários",command=self.edit_catalogue)
        self.library_button.pack(side="left",padx=8)
        self.reward_button=ttk.Button(controls,text="Recompensas",command=self.edit_rewards)
        self.reward_button.pack(side="left",padx=4)
        self.library_status=tk.StringVar()
        ttk.Label(controls,textvariable=self.library_status,foreground=MUTED).pack(side="left")
        ttk.Button(controls,text="Logs",command=self.show_log).pack(side="right")
        self.phase_labels=[]
        strip=ttk.Frame(outer)
        strip.pack(fill="x",pady=(0,8))
        for i,name in enumerate(PHASE_NAMES):
            strip.columnconfigure(i,weight=1,uniform="phase")
            label=tk.Label(strip,text=f"{i+1:02d}  {name}",bg=PANEL,fg=MUTED,
                           font=("TkDefaultFont",9,"bold"),padx=5,pady=11,anchor="w")
            label.grid(row=0,column=i,sticky="ew",padx=(0,4))
            self.phase_labels.append(label)
        self.status=tk.StringVar(value="Pronto para iniciar")
        self.detail=tk.StringVar()
        ttk.Label(outer,textvariable=self.status,font=("TkDefaultFont",13,"bold")).pack(anchor="w")
        ttk.Label(outer,textvariable=self.detail,foreground=MUTED,wraplength=1120).pack(anchor="w",pady=(3,5))
        progress_row=ttk.Frame(outer)
        progress_row.pack(fill="x",pady=(0,10))
        self.progress=ttk.Progressbar(progress_row,maximum=100)
        self.progress.pack(side="left",fill="x",expand=True)
        self.percent=tk.StringVar(value="0%")
        ttk.Label(progress_row,textvariable=self.percent,width=7,anchor="e",foreground=ACCENT,font=("TkDefaultFont",11,"bold")).pack(side="right",padx=(8,0))

        summary=ttk.Frame(outer)
        summary.pack(fill="x",pady=(0,10))
        self.metrics={}
        self.metric_titles={}
        for i,(key,title) in enumerate((("qualified","Qualificados"),("matches","Partidas de treino"),("cycle","Ciclos"),("elapsed","Tempo ativo"))):
            summary.columnconfigure(i,weight=1,uniform="metric")
            card=tk.Frame(summary,bg=PANEL,padx=12,pady=9)
            card.grid(row=0,column=i,sticky="ew",padx=(0,6))
            self.metric_titles[key]=tk.StringVar(value=title)
            tk.Label(card,textvariable=self.metric_titles[key],bg=PANEL,fg=MUTED,anchor="w").pack(fill="x")
            var=tk.StringVar(value="—")
            tk.Label(card,textvariable=var,bg=PANEL,fg=TEXT,font=("TkDefaultFont",17,"bold"),anchor="w").pack(fill="x")
            self.metrics[key]=var
        content=ttk.Frame(outer)
        content.pack(fill="both",expand=True)
        content.columnconfigure(0,weight=4,uniform="main")
        content.columnconfigure(1,weight=2,uniform="main")
        content.rowconfigure(0,weight=1)
        left=ttk.Frame(content)
        left.grid(row=0,column=0,sticky="nsew",padx=(0,10))
        ttk.Label(left,text="DESTAQUES  /  M: morte · V: vitória · I: integral · F: fruta",foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(0,5))
        self.board=tk.Canvas(left,bg=PANEL,highlightthickness=0)
        self.board.pack(fill="both",expand=True)
        self.board.bind("<Button-1>",self.select_highlight)
        right=ttk.Frame(content)
        right.grid(row=0,column=1,sticky="nsew")
        ttk.Label(right,text="POPULAÇÃO",foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(0,5))
        self.table=ttk.Treeview(right,columns=("model","coverage","wins","draws","validation","net"),show="headings",height=4,selectmode="none")
        for key,label,width in (("model","Rede / parâm.",90),("coverage","Progresso",105),("wins","Vitórias",60),("draws","Integrais",60),("validation","Validação",65),("net","Saldo",58)):
            self.table.heading(key,text=label)
            self.table.column(key,width=width,minwidth=42,anchor="center",stretch=True)
        self.table.pack(fill="x")
        for i,color in enumerate(COLORS):
            self.table.tag_configure(str(i),foreground=color)
        self.chart_title=tk.StringVar(value="OCUPAÇÃO  /  últimas partidas")
        ttk.Label(right,textvariable=self.chart_title,foreground=MUTED,font=("TkDefaultFont",10,"bold")).pack(anchor="w",pady=(13,5))
        self.chart=tk.Canvas(right,bg=PANEL,highlightthickness=0,height=150)
        self.chart.pack(fill="both",expand=True)
        console=ttk.Frame(outer)
        console.pack(fill="x",pady=(8,0))
        console_header=ttk.Frame(console)
        console_header.pack(fill="x")
        ttk.Label(console_header,text="CONSOLE  /  atividade da sessão",foreground=MUTED,font=("TkDefaultFont",9,"bold")).pack(side="left")
        self.follow_log=tk.BooleanVar(value=True)
        ttk.Checkbutton(console_header,text="Seguir logs",variable=self.follow_log).pack(side="right")
        console_body=ttk.Frame(console)
        console_body.pack(fill="x",pady=(4,0))
        self.console=tk.Text(console_body,bg=PANEL,fg=MUTED,insertbackground=TEXT,wrap="none",height=5,font=("TkFixedFont",9),relief="flat",padx=8,pady=4,state="disabled")
        scroll=ttk.Scrollbar(console_body,orient="vertical",command=self.console.yview)
        self.console.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        self.console.pack(side="left",fill="x",expand=True)
        self.console.tag_configure("error",foreground="#ff777e")
        self.console.tag_configure("milestone",foreground=ACCENT)
        self.log=tk.StringVar(value="Os modelos ficam temporários até a exportação.")
        ttk.Label(outer,textvariable=self.log,foreground=MUTED,wraplength=1150).pack(anchor="w",pady=(8,0))
        self.refresh_library()
        self.refresh_idle()
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.poll_id=root.after(250,self.poll)

    def refresh_library(self):
        from .opponents import catalogue_refs
        n=len(catalogue_refs(self.catalogue,"training"))+len(self.opponents)
        v=len(catalogue_refs(self.catalogue,"validation"))+len(self.validation)
        self.library_status.set(f"{n} treino  •  {v} validação")

    def refresh_idle(self):
        if self.process is not None or self.population_data:
            return
        count=8 if self.players.get()=="Battle Royale" else 4
        self.detail.set("4 métodos • orçamento por rede configurável • sem expansão ou poda" if self.players.get() in ("Experimento 1x1","Experimento PPO 1x1") else f"{count} redes independentes • sem limite de treinamento • conclusão por convergência")
        self.metrics["qualified"].set(f"0 / {count}")
        self.display_names=[chr(65+i) for i in range(count)]
        self.update_table([dict(name=name,status="pending",covered=0,self_matches=0) for name in self.display_names],0)
        self.last_sizes=None

    def edit_rewards(self):
        if self.process is not None:
            return
        window=tk.Toplevel(self.root)
        window.title("Configuração de recompensas")
        window.configure(bg=BG)
        window.transient(self.root)
        window.resizable(False,False)
        window.grab_set()
        panel=ttk.Frame(window,padding=14)
        panel.pack(fill="both",expand=True)
        ttk.Label(panel,text="Recompensas do treinamento",font=("TkDefaultFont",13,"bold")).grid(row=0,column=0,columnspan=3,sticky="w")
        ttk.Label(panel,text="Aplicadas a todas as redes na próxima sessão.\nGanhos não negativos; penalizações de morte negativas.",justify="left").grid(row=1,column=0,columnspan=3,sticky="w",pady=(4,12))
        fields=(
            ("survival","Turno concluído vivo"),("fruit","Fruta consumida"),
            ("win_base","Vitória (base)"),("win_direct_bonus","Bônus de vitória direta"),
            ("reverse","Morte: inversão"),("wall","Morte: parede"),
            ("self_body","Morte: corpo próprio"),("other_body","Morte: corpo adversário"),
            ("head_to_head","Morte: disputa de cabeças"),("starvation","Morte: fome"),
        )
        variables={}
        for row,(key,label) in enumerate(fields,2):
            ttk.Label(panel,text=label).grid(row=row,column=0,sticky="w",pady=3)
            variable=tk.StringVar(master=window,value=f"{getattr(self.reward_config,key):g}")
            variables[key]=variable
            ttk.Entry(panel,textvariable=variable,width=14).grid(row=row,column=1,sticky="ew",padx=(18,0))
            ttk.Label(panel,text=f"Padrão: {getattr(DEFAULT_REWARDS,key):+g}").grid(row=row,column=2,sticky="w",padx=(12,0))
        total=tk.StringVar(master=window)
        warning=tk.StringVar(master=window,value=self.reward_load_error or "")
        def preview(*_):
            try:
                profile=RewardConfig(**{key:float(var.get().strip().replace(",",".")) for key,var in variables.items()})
                total.set(f"Vitória passiva: +{profile.win_base:g}   |   Direta: +{profile.win_base+profile.win_direct_bonus:g}")
                # The current PPO uses gamma=.995. Warn, do not silently
                # alter explicitly requested experimental configurations.
                warning.set("Atenção: sobreviver pode valer mais que vencer." if profile.survival>=.005*profile.win_base else "")
                return profile
            except (ValueError,TypeError):
                total.set("Preencha todos os campos com valores válidos.")
                return None
        for var in variables.values():
            var.trace_add("write",preview)
        ttk.Label(panel,textvariable=total).grid(row=12,column=0,columnspan=3,sticky="w",pady=(12,3))
        ttk.Label(panel,textvariable=warning,wraplength=520).grid(row=13,column=0,columnspan=3,sticky="w")
        ttk.Label(panel,text="Causas simultâneas: aplica-se a penalização mais negativa.\nO bônus direto só é pago na vitória; empates não recebem bônus terminal.",justify="left",wraplength=520).grid(row=14,column=0,columnspan=3,sticky="w",pady=8)
        def fill(profile):
            for key,var in variables.items():
                var.set(f"{getattr(profile,key):g}")
            preview()
        def save():
            profile=preview()
            if profile is None:
                messagebox.showerror("Valores inválidos","Verifique os sinais e utilize números finitos com magnitude de até 1000.",parent=window)
                return
            try:
                profile.save(self.reward_path)
            except OSError as exc:
                messagebox.showerror("Falha ao salvar",str(exc),parent=window)
                return
            self.reward_config=profile
            self.reward_load_error=None
            window.destroy()
        buttons=ttk.Frame(panel)
        buttons.grid(row=15,column=0,columnspan=3,sticky="ew",pady=(8,0))
        ttk.Button(buttons,text="Restaurar padrão",command=lambda:fill(DEFAULT_REWARDS)).pack(side="left")
        ttk.Button(buttons,text="Recompensas originais",command=lambda:fill(LEGACY_REWARDS)).pack(side="left",padx=5)
        ttk.Button(buttons,text="Salvar",command=save).pack(side="right")
        ttk.Button(buttons,text="Cancelar",command=window.destroy).pack(side="right",padx=5)
        preview()
        if self.reward_load_error:
            warning.set("Não foi possível ler o perfil salvo; os padrões estão disponíveis.")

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
        data=self.population_data or {}
        complete=len(members)==2*data.get("players",2)
        choices=(["Todos os modelos"] if complete else [])+[p.name for p in members]
        choice = tk.StringVar(value=choices[0])
        ttk.Combobox(window,textvariable=choice,values=choices,state="readonly").pack(padx=12,pady=6)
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
            experimental=self.players.get() in ("Experimento 1x1","Experimento PPO 1x1")
            players=4 if self.players.get()=="Battle Royale" else 2
            reward_path=output/'rewards.json'
            self.reward_config.save(reward_path)
            seed=secrets.randbelow(2**31-8)
            cmd=experiment_command(output,training,seed,reward_path,int(self.experiment_steps.get()),"legacy" if self.players.get()=="Experimento PPO 1x1" else "ddqn") if experimental else population_command(output,players,training,validation,seed,reward_path)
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
        self.highlight_data={}
        self.playbacks={}
        self.display_names=[chr(65+i) for i in range(players*2)]
        self.stamps={}
        self.last_phase=None
        self.last_sizes=None
        self.progress["value"]=0
        self.percent.set("0%")
        self.log_offset=0
        self.console.configure(state="normal")
        self.console.delete("1.0","end")
        self.console.configure(state="disabled")
        self.follow_log.set(True)
        self.set_phase("preparation")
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
        self.reward_button.configure(state="disabled")
        self.mode_select.configure(state="disabled")
        self.budget_select.configure(state="disabled")

    def stop(self):
        if self.process is not None:
            (self.directory/"stop.request").touch()
            self.status.set("Interrupção solicitada")
            self.detail.set("Concluindo a rotação das quatro redes e verificando checkpoints." if self.players.get() in ("Experimento 1x1","Experimento PPO 1x1") else "Finalizando a etapa segura atual e salvando os modelos.")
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

    def update_log(self):
        path=self.directory/"train.log"
        try:
            self.log_offset,text=read_log_chunk(path,self.log_offset)
        except OSError:
            return
        if not text:
            return
        self.console.configure(state="normal")
        for line in text.splitlines(keepends=True):
            tag="error" if any(word in line.lower() for word in ("error","traceback","failed","fatal")) else "milestone" if line.startswith(("[Experiment]","[Evaluation]","[Setup]","[Population]","[Qualification]","[Self-Play]","[Verification]","[Validation]","[Growth]","[Batch]","[Pruning]")) else ""
            self.console.insert("end",line,tag)
        lines=int(self.console.index("end-1c").split(".")[0])
        if lines>LOG_LINES:
            self.console.delete("1.0",f"{lines-LOG_LINES+1}.0")
        chars=self.console.count("1.0","end-1c","chars")
        if chars and chars[0]>2*LOG_LIMIT:
            self.console.delete("1.0",f"1.0+{chars[0]-2*LOG_LIMIT}c")
        self.console.configure(state="disabled")
        if self.follow_log.get():
            self.console.see("end")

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
            highlights_changed=False
            if self.directory:
                self.update_log()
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
                for name in self.display_names:
                    filename=f"highlights_{name}.json"
                    if self.changed(filename):
                        highlights=read_json(self.directory/filename)
                        if highlights:
                            self.highlight_data[name]=highlights
                            highlights_changed=True
                if self.process is not None and self.process.poll() is not None:
                    code=self.process.wait()
                    self.process=None
                    stopped=(self.directory/"stop.request").exists()
                    completed=self.population_data and self.population_data["phase"]=="completed"
                    if code!=0:
                        self.status.set(f"Falha na execução ({code}) — consulte Logs")
                        self.detail.set("A execução terminou com erro. Os checkpoints válidos podem ser exportados.")
                    elif stopped and not completed:
                        self.status.set("Interrompido com segurança")
                        self.detail.set("Modelos salvos até o último ponto seguro, quando disponíveis.")
                    elif completed:
                        self.status.set("Experimento concluído" if self.population_data.get("experiment") else "Treinamento e validação concluídos")
                        self.detail.set("Orçamento experimental concluído; compare métricas e exporte os modelos." if self.population_data.get("experiment") else "A população atingiu a condição de convergência e concluiu a avaliação independente.")
                    else:
                        self.status.set("Execução encerrada — objetivo não confirmado")
                        self.detail.set("Consulte os logs e exporte os checkpoints disponíveis.")
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.library_button.configure(state="normal")
                    self.reward_button.configure(state="normal")
                    self.mode_select.configure(state="readonly")
                    self.budget_select.configure(state="readonly")
                    self.export_button.configure(state="normal" if self.has_checkpoint() else "disabled")
                    self.log.set("Exporte os modelos antes de fechar ou iniciar outra sessão.")
            sizes=(self.board.winfo_width(),self.board.winfo_height(),self.chart.winfo_width(),self.chart.winfo_height())
            resized=sizes!=self.last_sizes
            self.last_sizes=sizes
            playing=self.advance_highlights()
            if changed or highlights_changed or resized or playing:
                self.draw_arenas()
            if changed or resized:
                self.draw_chart()
        except (OSError,ValueError,KeyError) as exc:
            self.log.set(f"Falha na leitura da telemetria: {exc}")
        finally:
            self.poll_id=self.root.after(250,self.poll)

    def set_phase(self,phase):
        if phase=="validation_setup":
            phase="validation"
        if phase in PHASES:
            self.last_phase=phase
        current=PHASES.index(self.last_phase) if self.last_phase in PHASES else -1
        for i,label in enumerate(self.phase_labels):
            label.configure(bg=ACCENT if i==current else PANEL,fg=BG if i==current else ACCENT if i<current else MUTED)

    def update_population(self):
        data=self.population_data
        agents=data["agents"]
        self.display_names=[a["name"] for a in agents]
        phase=data["phase"]
        self.set_phase(phase)
        progress,total,label=phase_progress(data,self.reports)
        if phase!="stopped":
            value=100*progress/max(1,total)
            self.progress["value"]=value
            self.percent.set(f"{value:.0f}%")
        if self.process is not None and not (self.directory/"stop.request").exists():
            self.status.set("Comparação experimental 1x1" if phase=="experiment" else "Preparando validação" if phase=="validation_setup" else PHASE_NAMES[PHASES.index(phase)] if phase in PHASES else "Interrompido")
            detail=f"{label}: {progress}/{total}" if total else label
            if phase in ("preparation","validation_setup"):
                setup=data.get("setup") or {}
                detail+=f"  •  {setup.get('ready',0)}/{setup.get('count',0)} adversários prontos"
                if setup.get("current"):
                    detail+=f"  •  {setup['current']} — {SETUP_NAMES.get(setup.get('stage'),'Preparando')}"
            if phase=="pruning":
                p=data.get("pruning") or {}
                detail+=f"  •  {PRUNE_NAMES.get(p.get('stage'),'Poda')} · tentativa {p.get('attempt',0)}"
                if p.get("games"):
                    detail+=f" · {p.get('tested',0)}/{p['games']} testes"
            if phase=="self_play":
                detail+=f"  •  Rodadas concluídas: {data.get('completed_rounds',0)}/{data['rounds']}"
                if data.get("pending_steps"):
                    detail+=f" · {data['pending_steps']} transições em coleta"
            if data.get("active_agent"):
                detail+=f"  •  Rede {data['active_agent']}"
                active=next((a for a in agents if a["name"]==data["active_agent"]),{})
                if phase=="qualification" and active.get("rollout_target"):
                    detail+=f"  •  Lote {active['rollout_target']} transições"
                trend=active.get("reward_trend") or {}
                if active.get("trend_matches"):
                    detail+=f"  •  Bônus +{trend['bonus']:.2f} / perdas −{trend['loss']:.2f} ({active['trend_matches']} partidas)"
                if active.get("status")=="evaluating":
                    e=data.get("evaluation_progress",{})
                    detail+=f"  •  Avaliação greedy: {e.get('done',0)}/{e.get('total',0)} partidas"
                elif data.get("suite")=="ddqn" and active.get("optimizer_updates") is not None:
                    detail+=f"  •  {active['optimizer_updates']:,} atualizações · ε {active.get('exploration_rate',0):.1%}"
            self.detail.set(detail)
        qualified=sum(a["status"]=="qualified" for a in agents)
        matches=sum(a["matches"] for a in agents)+sum(a["self_matches"] for a in agents)//data["players"]
        self.metrics["qualified"].set(f"{sum(a.get('steps',0)>=data.get('budget',1) for a in agents)} / {len(agents)}" if data.get("experiment") else f"{qualified} / {len(agents)}")
        self.metrics["matches"].set(f"{matches:,}")
        self.metrics["cycle"].set(str(data["cycle"]))
        seconds=int(data["elapsed_seconds"])
        self.metrics["elapsed"].set(f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}")
        self.update_table(agents,data["opponent_count"])

    def update_table(self,agents,total):
        experimental=bool((self.population_data or {}).get("experiment")) if self.population_data else self.players.get() in ("Experimento 1x1","Experimento PPO 1x1")
        self.metric_titles["qualified"].set("Orçamento concluído" if experimental else "Qualificados")
        self.metric_titles["cycle"].set("Rotações" if experimental else "Ciclos")
        self.table.heading("model",text="Rede / método" if experimental else "Rede / parâm.")
        for col,label in (("coverage","Transições" if experimental else "Progresso"),("draws","Turnos" if experimental else "Integ."),("validation","Frutas" if experimental else "Validação")):
            self.table.heading(col,text=label)
        evaluated=experimental and (self.population_data or {}).get("suite")=="ddqn"
        self.chart_title.set("SOBREVIVÊNCIA / avaliação sem exploração" if evaluated else "SOBREVIVÊNCIA / treino" if experimental else "OCUPAÇÃO  /  últimas partidas")
        self.table.heading("wins",text="Vitórias aval." if evaluated else "Vitórias")
        self.table.heading("net",text="Saldo aval." if evaluated else "Saldo")
        self.table.configure(height=len(agents))
        names={a["name"] for a in agents}
        for item in self.table.get_children():
            if item not in names:
                self.table.delete(item)
        for i,a in enumerate(agents):
            n=a.get("self_matches",0)
            report=self.reports.get(a["name"],{})
            validation=report.get("win_rate")
            coverage=member_progress(self.population_data or {},a)
            phase=(self.population_data or {}).get("phase")
            win_rate=a.get("qualifying_win_rate") if phase in ("preparation","initialization","qualification") or not n else a.get("wins",0)/n
            name=a["name"]+(f" · {compact_count(a['parameters'])}" if a.get("parameters") else "")
            trend=a.get("reward_trend") or {}
            vals=(name,coverage,f"{win_rate:.1%}" if win_rate is not None else "—",
                  f"{a.get('full_draws',0)/n:.1%}" if n else "—",
                  f"{validation:.1%}" if validation is not None else "—",
                  f"{trend['net']:+.2f}" if a.get("trend_matches") else "—")
            if experimental:
                def number(key):
                    value=a.get(key)
                    return f"{value:.2f}" if value is not None else "—"
                vals=(a["name"]+" · "+a.get("method",""),coverage,vals[2],number("mean_survived_turns"),number("mean_fruits"),vals[5])
                if evaluated:
                    e=a.get("evaluation")
                    vals=(vals[0],coverage,f"{e['win_rate']:.1%}" if e else "—",f"{e['survival']:.2f}" if e else "—",f"{e['fruits']:.2f}" if e else "—",f"{e['reward']:+.2f}" if e else "—")
            if self.table.exists(a["name"]):
                self.table.item(a["name"],values=vals,tags=(str(i),))
            else:
                self.table.insert("","end",iid=a["name"],values=vals,tags=(str(i),))

    def playback(self,name):
        return self.playbacks.setdefault(name,dict(clip=None,index=0,hold=0,event_hold=0,seen={}))

    def start_clip(self,name,clip):
        state=self.playback(name)
        state.update(clip=clip,index=0,hold=0,event_hold=0)
        state["seen"][clip["kind"]]=clip["id"]

    def advance_highlights(self):
        changed=False
        for name in self.display_names:
            state=self.playback(name)
            clip=state["clip"]
            if clip and state["index"]==clip["event_index"] and state["event_hold"]<2:
                state["event_hold"]+=1
                continue
            if clip and state["index"]<len(clip["frames"])-1:
                state["index"]+=1
                changed=True
                continue
            if clip and state["hold"]<3:
                state["hold"]+=1
                continue
            events=self.highlight_data.get(name,{}).get("events",{})
            candidate=next_clip(events,state["seen"])
            if candidate:
                self.start_clip(name,candidate)
                changed=True
        return changed

    def select_highlight(self,event):
        # One binding for the entire canvas lifetime.
        for tag in self.board.gettags("current"):
            if tag.startswith("event:"):
                _,name,kind=tag.split(":")
                clip=self.highlight_data.get(name,{}).get("events",{}).get(kind)
                if clip:
                    self.start_clip(name,clip)
                    self.draw_arenas()
                return

    def draw_arenas(self):
        canvas=self.board
        canvas.delete("all")
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if w<30 or h<30:
            return
        names=self.display_names
        cols=2 if len(names)==4 else 4
        rows=(len(names)+cols-1)//cols
        bw,bh=w/cols,h/rows
        data=self.population_data or {}
        agents={a["name"]:a for a in data.get("agents",[])}
        for j,name in enumerate(names):
            x0,y0=(j%cols)*bw,(j//cols)*bh
            color=COLORS[ord(name)-65]
            canvas.create_rectangle(x0+3,y0+3,x0+bw-3,y0+bh-3,fill=BG,outline=GRID)
            method=agents.get(name,{}).get("method")
            canvas.create_text(x0+10,y0+13,anchor="w",text=f"Rede {name} · {method}" if method else f"Rede {name}",fill=color,font=("TkDefaultFont",10,"bold"))
            state=self.playback(name)
            clip=state["clip"]
            events=self.highlight_data.get(name,{}).get("events",{})
            counts=self.highlight_data.get(name,{}).get("counts",{})
            agent=agents.get(name,{})
            phase=data.get("phase")
            label=STATUS_NAMES.get(agent.get("status","pending"),"Aguardando")
            if data.get("experiment") and agent.get("warmup") and phase=="experiment":
                label="Coleta inicial"
            if agent.get("status")=="evaluating":
                label="Avaliando (ε=0)"
            if phase=="initialization":
                label="Pronta" if j<data.get("initialized",0) else "Aguardando"
            elif phase=="self_play":
                label="Self-Play"
            elif phase=="verification":
                label="Verificação"
            elif phase=="pruning":
                label={"pending":"Aguardando","search":"Em poda","finished":"Compactada","unchanged":"Preservada","rolled_back":"Restaurada"}.get(agent.get("prune_status"),"Poda")
            elif phase=="validation":
                label="Validação" if data.get("active_agent")==name else "Aguardando"
            elif phase=="completed":
                label="Concluído"
            elif phase=="stopped":
                label="Interrompido"
            canvas.create_text(x0+bw-8,y0+13,anchor="e",text=label,fill=MUTED,font=("TkDefaultFont",8))
            if clip:
                kind=clip["kind"]
                reward=clip["reward"]
                caption="Empate integral" if kind=="full_board_draw" else f"{EVENT_NAMES[kind]}  {reward:+g}"
                caption=caption.replace(".",",")
                event_color=EVENT_COLORS[kind]
                current=state["index"]
                board=clip["frames"][current]
                group=clip["group"]
                event_frame=current==clip["event_index"]
                canvas.create_text(x0+bw/2,y0+32,text=caption,fill=event_color,font=("TkDefaultFont",10,"bold"))
                n=board["size"]
                cell=max(.5,min((bw-18)/n,(bh-88)/n))
                ox=x0+(bw-cell*n)/2
                oy=y0+44+max(0,(bh-88-cell*n)/2)
                canvas.create_rectangle(ox,oy,ox+n*cell,oy+n*cell,fill=GRID,outline=event_color if event_frame else PANEL,width=2 if event_frame else 1)
                for k in range(1,n):
                    canvas.create_line(ox+k*cell,oy,ox+k*cell,oy+n*cell,fill=PANEL)
                    canvas.create_line(ox,oy+k*cell,ox+n*cell,oy+k*cell,fill=PANEL)
                for x,y in board["food"]:
                    a,b=ox+x*cell,oy+y*cell
                    canvas.create_oval(a+cell*.24,b+cell*.24,a+cell*.76,b+cell*.76,fill="#ff777e",outline="")
                for seat,snake in enumerate(board["snakes"]):
                    fatal=seat==clip["seat"] and kind=="death" and event_frame
                    if not snake["alive"] and not fatal:
                        continue
                    other=group[seat] if seat<len(group) else ""
                    shade=COLORS[ord(other)-65] if len(other)==1 and other in "ABCDEFGH" else MUTED
                    if fatal:
                        shade=EVENT_COLORS["death"]
                    for k,(x,y) in enumerate(snake["body"]):
                        if 0<=x<n and 0<=y<n:
                            a,b=ox+x*cell,oy+y*cell
                            pad=cell*.08
                            canvas.create_rectangle(a+pad,b+pad,a+cell-pad,b+cell-pad,fill=shade,
                                outline=TEXT if k==0 and seat==clip["seat"] else "")
                event_phase={"qualification":"Qualificação","self_play":"Self-Play","verification":"Verificação","pruning":"Poda","validation":"Validação"}.get(clip["phase"],clip["phase"])
                canvas.create_text(x0+bw/2,y0+bh-36,text=f"{event_phase} · turno {board['turn']}",fill=MUTED,font=("TkDefaultFont",8))
            else:
                canvas.create_text(x0+bw/2,y0+bh/2,text="Aguardando\neventos reais",fill=MUTED,justify="center")
            labels={"death":"M","win":"V","full_board_draw":"I","fruit":"F"}
            for k,kind in enumerate(EVENT_ORDER):
                left=x0+7+k*(bw-14)/4
                right=x0+7+(k+1)*(bw-14)/4-2
                tags=(f"event:{name}:{kind}",) if kind in events else ()
                canvas.create_rectangle(left,y0+bh-25,right,y0+bh-7,fill=PANEL,outline="",tags=tags)
                canvas.create_text((left+right)/2,y0+bh-16,text=f"{labels[kind]} {compact_count(counts.get(kind,0))}",
                    fill=EVENT_COLORS[kind] if kind in events else MUTED,font=("TkDefaultFont",8),tags=tags)

    def draw_experiment_chart(self,c,w,h):
        agents=self.population_data["agents"]
        curve_key="evaluation_curve" if self.population_data.get("suite")=="ddqn" else "curve"
        points=[p for a in agents for p in a.get(curve_key,[]) if p["survival"] is not None]
        if not points:
            c.create_text(w/2,h/2,text="Aguardando partidas",fill=MUTED)
            return
        left,right,top,bottom=43,w-14,18,h-30
        upper=max(10,max(p["survival"] for p in points))
        low=min(p["steps"] for p in points)
        high=max(p["steps"] for p in points)
        for fraction in (0,.5,1):
            y=bottom-fraction*(bottom-top)
            c.create_line(left,y,right,y,fill=GRID)
            c.create_text(left-5,y,text=f"{upper*fraction:.0f}",fill=MUTED,anchor="e")
        for i,a in enumerate(agents):
            xy=[]
            for p in a.get(curve_key,[]):
                if p["survival"] is not None:
                    xy.extend((left+(p["steps"]-low)*(right-left)/max(1,high-low),
                               bottom-p["survival"]/upper*(bottom-top)))
            if len(xy)>=4:
                c.create_line(*xy,fill=COLORS[i],width=2)
            elif xy:
                x,y=xy
                c.create_oval(x-2,y-2,x+2,y+2,fill=COLORS[i],outline="")
        c.create_text(left,h-12,text=f"{low:,} — {high:,} transições",fill=MUTED,anchor="w")

    def draw_chart(self):
        c=self.chart
        c.delete("all")
        w,h=c.winfo_width(),c.winfo_height()
        if w<80 or h<60:
            return
        if (self.population_data or {}).get("experiment"):
            self.draw_experiment_chart(c,w,h)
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
