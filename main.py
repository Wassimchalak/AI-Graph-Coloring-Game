from __future__ import annotations

import csv
import json
import math
import random
import tkinter as tk
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

import networkx as nx

from csp_solver import validate_coloring

ROOT = Path(__file__).resolve().parent
CLUSTER_LABELS = ("Easy", "Medium", "Hard", "Very Hard")
LEVELS_PER_CLUSTER = 6
LEVELS = tuple(range(1, len(CLUSTER_LABELS) * LEVELS_PER_CLUSTER + 1))
SCORE_SCALE = 10**12
MIN_DEGREE_GAP = 0.05
MAX_MEDIUM_VERTICES = 30
MIN_HARD_VERTICES = 31
MAX_HARD_VERTICES = 50
MIN_VERY_HARD_VERTICES = 51
MAX_VERTICES = 70
ADVANCED_DEGREE_GAP = 0.075
COLORS = (("Red", "#E74C3C"), ("Green", "#16A34A"),
          ("Blue", "#2563EB"), ("Yellow", "#FACC15"))
BG = "#F3F5F8"
TEXT = "#182230"
MUTED = "#667085"
EDGE = "#9AA4B2"
FOCUS = "#2563EB"
CONFLICT = "#DC2626"


@dataclass
class Puzzle:
    graph_id: str
    graph: nx.Graph
    num_colors: int
    difficulty: str
    solution: dict[int, int]
    assignments: int
    backtracks: int
    time_ms: float
    effort_score: float
    avg_degree: float
    level: int


def level_name(number):

    if number not in LEVELS:
        raise ValueError("Invalid level number")
    return f"Level {number}"


class PuzzleBank:

    def __init__(self, path=ROOT / "puzzle_bank.csv", seed=None):
        self.rng = random.Random(seed)
        self.by_difficulty = defaultdict(list)
        self.by_level = defaultdict(list)
        self.used = set()
        ids = set()
        with Path(path).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                graph_id = row["graph_id"]
                if graph_id in ids:
                    raise ValueError(f"Duplicate graph ID: {graph_id}")
                ids.add(graph_id)
                vertices = json.loads(row["vertices"])
                edges = json.loads(row["edges"])
                graph = nx.Graph()
                graph.add_nodes_from(vertices)
                graph.add_edges_from(edges)
                k = int(float(row["num_colors"]))
                solution = {int(v): int(c) for v, c in json.loads(row["solution"]).items()}
                label = row["verified_difficulty"]
                level = int(row["level"])
                score = float(row["effort_score"])
                degree = float(row["avg_degree"])
                if (label not in CLUSTER_LABELS or not 1 <= k <= len(COLORS)
                        or not math.isfinite(score) or not math.isfinite(degree)
                        or not math.isclose(degree, 2*graph.number_of_edges()/max(len(graph), 1), abs_tol=1e-12)
                        or not 0 <= level <= len(LEVELS)
                        or (level > 0 and label == "Medium" and len(graph) > MAX_MEDIUM_VERTICES)
                        or (level > 0 and label == "Hard" and not MIN_HARD_VERTICES <= len(graph) <= MAX_HARD_VERTICES)
                        or (level > 0 and label == "Very Hard" and not MIN_VERY_HARD_VERTICES <= len(graph) <= MAX_VERTICES)
                        or (level > 0 and label != CLUSTER_LABELS[(level-1)//LEVELS_PER_CLUSTER])
                        or set(graph) != set(vertices) or set(solution) != set(vertices)
                        or any(u == v for u, v in edges)
                        or not vertices or not nx.is_connected(graph)
                        or not validate_coloring(graph, solution, k)[0]):
                    raise ValueError(f"Invalid stored puzzle: {graph_id}")
                puzzle = Puzzle(
                    graph_id, graph, k, label, solution, int(row["assignments"]),
                    int(row["backtracks"]), float(row["time_ms"]), score, degree, level)
                self.by_difficulty[label].append(puzzle)
                if puzzle.level:
                    self.by_level[puzzle.level].append(puzzle)
        for level in LEVELS:
            if not self.by_level[level]:
                raise ValueError(f"No puzzles for level {level}.")

        previous_max_score = None
        previous_max_degree = None
        gaps = []
        for level in LEVELS:
            scores = [round(p.effort_score*SCORE_SCALE) for p in self.by_level[level]]
            degrees = [p.avg_degree for p in self.by_level[level]]
            if previous_max_score is not None:
                gap = min(scores)-previous_max_score
                if gap <= 0:
                    raise ValueError(f"Invalid score ordering at level {level}.")
                required_degree_gap = ADVANCED_DEGREE_GAP if level > 2*LEVELS_PER_CLUSTER else MIN_DEGREE_GAP
                if min(degrees)-previous_max_degree < required_degree_gap-1e-12:
                    raise ValueError(f"Invalid average-degree ordering at level {level}.")
                gaps.append(gap)
            previous_max_score = max(scores)
            previous_max_degree = max(degrees)

        previous_gap = 0
        for c in range(len(CLUSTER_LABELS)):
            start = max(0, c*LEVELS_PER_CLUSTER-1)
            stop = (c+1)*LEVELS_PER_CLUSTER-1
            gap = min(gaps[start:stop])
            if gap <= previous_gap:
                raise ValueError(f"Difficulty gap does not increase in {CLUSTER_LABELS[c]}.")
            previous_gap = gap

    def choose(self, level):
        available = [p for p in self.by_level[level] if p.graph_id not in self.used]
        if not available:
            raise ValueError(f"No unused puzzles remain for level {level}.")
        puzzle = self.rng.choice(available)
        self.used.add(puzzle.graph_id)
        return puzzle


class Game:
    def __init__(self, root, bank):
        self.root, self.bank = root, bank

        self.level_puzzles = {}
        self.completed_levels = set()
        self.level = 0
        self.puzzle = None
        self.assignment = {}
        self.shown = False
        self.selected = set()
        self.hovered = None
        self.conflicts = set()
        self.positions = {}
        self.node_items, self.edge_items = {}, {}
        self.resize_job = None
        root.title("Graph Coloring Game")
        root.configure(bg=BG)
        root.geometry("1160x760")
        root.minsize(850, 590)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(9, 8))
        style.configure("Primary.TButton", background=FOCUS, foreground="white")
        style.map("Primary.TButton", background=[("disabled", "#A4ADBA"), ("active", "#1D4ED8")],
                  foreground=[("disabled", "white")])

        header = tk.Frame(root, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(12, 8))
        tk.Label(header, text="Graph Coloring Game", bg=BG, fg=TEXT,
                 font=("Segoe UI", 22, "bold")).pack(side="left")
        self.progress = tk.Label(header, bg=BG, fg=MUTED, font=("Segoe UI", 11))
        self.progress.pack(side="right")
        jump = tk.Frame(header, bg=BG)
        jump.pack(side="right", padx=(0, 18))
        tk.Label(jump, text=f"Jump to level (1–{len(LEVELS)}):", bg=BG,
                 fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, 6))
        self.jump_entry = ttk.Entry(jump, width=5, justify="center")
        self.jump_entry.pack(side="left", padx=(0, 5))
        self.jump_entry.insert(0, "1")
        self.jump_entry.bind("<Return>", lambda _event: self.jump_to_level())
        ttk.Button(jump, text="Go", command=self.jump_to_level).pack(side="left")

        body = tk.Frame(root, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 12))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=250)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="white", highlightbackground="#D0D5DD", highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, bg="white", highlightthickness=0, width=1, height=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", self.on_leave)
        self.status = tk.Label(left, text="", anchor="w", justify="left", bg="#EFF6FF",
                               fg="#1D4ED8", font=("Segoe UI", 10), padx=12, pady=8)
        self.status.grid(row=1, column=0, sticky="ew")

        side = tk.Frame(body, bg="white", padx=14, pady=12,
                        highlightbackground="#D0D5DD", highlightthickness=1)
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(3, weight=1)

        info = tk.Frame(side, bg="white")
        info.grid(row=0, column=0, sticky="ew")
        self.level_text = tk.Label(info, bg="white", fg=TEXT, font=("Segoe UI", 16, "bold"),
                                   anchor="w")
        self.level_text.pack(fill="x")
        self.difficulty_picker = ttk.Combobox(info, values=CLUSTER_LABELS,
                                               state="readonly", width=18)
        self.difficulty_picker.pack(fill="x", pady=(3, 0))
        self.difficulty_picker.bind("<<ComboboxSelected>>", self.select_difficulty)
        self.details = tk.Label(info, bg="white", fg=MUTED, font=("Segoe UI", 10),
                                anchor="w", justify="left")
        self.details.pack(fill="x", pady=(3, 7))
        ttk.Separator(side).grid(row=1, column=0, sticky="ew", pady=(0, 8))
        helpbox = tk.Frame(side, bg="white")
        helpbox.grid(row=2, column=0, sticky="ew")
        tk.Label(helpbox, text="Available colors", fg=TEXT, bg="white",
                 font=("Segoe UI", 11, "bold"), anchor="w").pack(fill="x")
        self.legend = tk.Frame(helpbox, bg="white")
        self.legend.pack(fill="x", pady=(4, 8))
        tk.Label(helpbox, text="How to play", fg=TEXT, bg="white",
                 font=("Segoe UI", 11, "bold"), anchor="w").pack(fill="x")
        tk.Label(helpbox, text="Click a vertex to cycle colors.\nHover a vertex to trace its edges.\nClick an edge to highlight both endpoints' neighborhoods.",
                 fg=MUTED, bg="white", font=("Segoe UI", 9), anchor="w",
                 justify="left", wraplength=220).pack(fill="x", pady=(3, 0))
        actions = tk.Frame(side, bg="white")
        actions.grid(row=4, column=0, sticky="sew")
        actions.columnconfigure(0, weight=1)
        for i, (title, command) in enumerate([
            ("Check Answer", self.check), ("Show AI Solution", self.show_solution),
            ("Reset Colors", self.reset), ("Next Harder Instance", self.next_level),
        ]):
            btn = ttk.Button(actions, text=title, command=command,
                             style="Primary.TButton" if i in (0,3) else "TButton")
            btn.grid(row=i, column=0, sticky="ew", pady=(5, 0))
            if i == 3:
                self.next_button = btn
        self.load_level()

        root.update_idletasks()
        min_height = max(590, header.winfo_reqheight() + side.winfo_reqheight() + 58)
        root.minsize(850, min_height)
        if root.winfo_height() < min_height:
            root.geometry(f"1160x{min_height}")

    def feedback(self, message, kind="info"):
        colors = {"info": ("#EFF6FF", "#1D4ED8"), "error": ("#FEE2E2", "#991B1B"),
                  "success": ("#DCFCE7", "#166534")}
        bg, fg = colors[kind]
        self.status.configure(text=message, bg=bg, fg=fg)

    def puzzle_for_level(self):
        if self.level not in self.level_puzzles:
            self.level_puzzles[self.level] = self.bank.choose(LEVELS[self.level])
        return self.level_puzzles[self.level]

    def jump_to_level(self):

        try:
            target = int(self.jump_entry.get().strip())
            if not 1 <= target <= len(LEVELS):
                raise ValueError
        except ValueError:
            self.feedback(f"Enter a whole level number from 1 to {len(LEVELS)}.", "error")
            return
        if target == self.level + 1:
            return
        self.level = target - 1
        self.load_level()

    def select_difficulty(self, _event=None):

        label = self.difficulty_picker.get()
        if label in CLUSTER_LABELS:
            target = CLUSTER_LABELS.index(label)*LEVELS_PER_CLUSTER
            if target != self.level:
                self.level = target
                self.load_level()

    def load_level(self):
        self.puzzle = self.puzzle_for_level()
        self.jump_entry.delete(0, "end")
        self.jump_entry.insert(0, str(self.level + 1))
        self.assignment, self.conflicts, self.selected = {}, set(), set()
        self.hovered, self.shown = None, False
        self.next_button.configure(state="disabled",
                                   text="Finish Game" if self.level == len(LEVELS)-1 else "Next Harder Instance")
        p = self.puzzle
        self.progress.configure(text=f"Level {self.level+1} / {len(LEVELS)}")
        self.level_text.configure(text=f"{p.difficulty} {self.level%LEVELS_PER_CLUSTER+1} / {LEVELS_PER_CLUSTER}")
        self.difficulty_picker.set(p.difficulty)
        self.details.configure(text=f"{len(p.graph)} vertices • {p.graph.number_of_edges()} edges\n{p.num_colors} colors • {p.graph_id}\nEffort score: {p.effort_score:.6f}\nAverage degree: {p.avg_degree:.3f}")
        for w in self.legend.winfo_children():
            w.destroy()
        for i, (name, color) in enumerate(COLORS[:p.num_colors]):
            cell = tk.Frame(self.legend, bg="white")
            cell.grid(row=i//2, column=i%2, sticky="w", padx=(0, 8), pady=2)
            tk.Label(cell, text="  ", bg=color, width=2).pack(side="left")
            tk.Label(cell, text=name, bg="white", fg=TEXT, font=("Segoe UI", 9)).pack(side="left", padx=4)
        self.compute_layout()
        self.draw()
        self.feedback("Color every vertex. Adjacent vertices must have different colors.")

    def compute_layout(self):
        graph = self.puzzle.graph
        if len(graph) <= 16:
            self.positions = nx.kamada_kawai_layout(graph)
        else:
            self.positions = nx.spring_layout(graph, seed=7, k=2.1/math.sqrt(len(graph)), iterations=350)

    def on_resize(self, event):
        self.status.configure(wraplength=max(100, event.width-20))
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(70, self.redraw)

    def redraw(self):
        self.resize_job = None
        self.draw()

    @staticmethod
    def edge_key(u, v):
        return tuple(sorted((u, v)))

    def fit_positions(self, positions, width, height):
        margin = 32
        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        scale = min(max(1, width-2*margin)/max(1e-8, max(xs)-min(xs)),
                    max(1, height-2*margin)/max(1e-8, max(ys)-min(ys)))
        cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        return {v: (width/2+(p[0]-cx)*scale, height/2+(p[1]-cy)*scale)
                for v, p in positions.items()}

    def draw(self):
        if self.puzzle is None:
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w <= 2 or h <= 2:
            return
        self.canvas.delete("all")
        self.node_items, self.edge_items = {}, {}
        pts = self.fit_positions(self.positions, w, h)
        def min_dist(points):
            coordinates = list(points.values())
            return min((math.dist(a,b) for i,a in enumerate(coordinates)
                        for b in coordinates[i+1:]), default=100)

        if min_dist(pts) < 22:
            alternative = self.fit_positions(nx.circular_layout(self.puzzle.graph), w, h)
            if min_dist(alternative) > min_dist(pts):
                pts = alternative
            if len(self.puzzle.graph) > 45:
                ordered = sorted(self.positions, key=lambda v: math.hypot(*self.positions[v]))
                inner_count = round(len(ordered)*0.38)
                rings = {}
                for vertices, radius, offset in [(ordered[:inner_count], 0.55, 0.5),
                                                  (ordered[inner_count:], 1.0, 0.0)]:
                    vertices.sort(key=lambda v: math.atan2(self.positions[v][1], self.positions[v][0]))
                    for i,v in enumerate(vertices):
                        angle = 2*math.pi*(i+offset)/len(vertices)
                        rings[v] = (radius*math.cos(angle), radius*math.sin(angle))
                alternative = self.fit_positions(rings, w, h)
                if min_dist(alternative) > min_dist(pts):
                    pts = alternative
        r = max(6, min(19, (min_dist(pts)-3)/2))
        self.pixel_points, self.radius = pts, r
        for u, v in self.puzzle.graph.edges:
            self.edge_items[self.edge_key(u,v)] = self.canvas.create_line(
                *pts[u], *pts[v], fill=EDGE, width=1.7)
        for v, (x,y) in pts.items():
            circle = self.canvas.create_oval(x-r,y-r,x+r,y+r, fill="white", outline=TEXT, width=2)
            label = self.canvas.create_text(x,y,text=str(v+1),
                                          font=("Segoe UI", max(8, int(r*.65)), "bold"), fill=TEXT)
            self.node_items[v] = (circle, label)
        self.paint()

    def hit(self, x, y):
        if not self.node_items:
            return None, None

        for v, p in self.pixel_points.items():
            if math.dist((x,y), p) <= self.radius+2:
                return "node", v
        nearest, distance = None, 7
        for (u,v) in self.edge_items:
            ax,ay = self.pixel_points[u]; bx,by = self.pixel_points[v]
            dx,dy = bx-ax,by-ay
            t = max(0,min(1,((x-ax)*dx+(y-ay)*dy)/max(dx*dx+dy*dy,1e-8)))
            d = math.dist((x,y),(ax+t*dx,ay+t*dy))
            if d < distance:
                nearest, distance = (u,v), d
        return ("edge", nearest) if nearest is not None else (None,None)

    def on_motion(self, event):
        kind, value = self.hit(event.x,event.y)
        new = value if kind == "node" else None
        self.canvas.configure(cursor="hand2" if kind else "arrow")
        if new != self.hovered:
            self.hovered = new
            self.paint()

    def on_leave(self, _event):
        self.hovered = None
        self.paint()

    def on_click(self, event):
        kind, value = self.hit(event.x,event.y)
        if kind == "node":
            self.selected = {value}
            if not self.shown:
                color = (self.assignment.get(value, -1)+1) % (self.puzzle.num_colors+1)
                if color == self.puzzle.num_colors:
                    self.assignment.pop(value, None)
                else:
                    self.assignment[value] = color
                self.next_button.configure(state="disabled")
                self.conflicts.clear()
                self.feedback(f"{len(self.assignment)}/{len(self.puzzle.graph)} vertices colored. Check Answer when ready.")
        elif kind == "edge":
            self.selected = set(value)
        else:
            self.selected.clear()
            self.hovered = None
        self.paint()

    def paint(self):
        if not self.puzzle:
            return
        endpoints = {self.hovered} if self.hovered is not None else self.selected
        neighbors = set(endpoints)
        for v in endpoints:
            neighbors.update(self.puzzle.graph.neighbors(v))
        for edge, item in self.edge_items.items():
            active = bool(endpoints.intersection(edge))
            color = CONFLICT if edge in self.conflicts else FOCUS if active else "#D9DFE7" if endpoints else EDGE
            self.canvas.itemconfigure(item, fill=color, width=3.5 if active or edge in self.conflicts else 1.6)
            if active or edge in self.conflicts:
                self.canvas.tag_raise(item)
        conflict_vertices = {v for edge in self.conflicts for v in edge}
        for v,(circle,label) in self.node_items.items():
            color = self.assignment.get(v)
            fill = "white" if color is None else COLORS[color][1]
            outline = CONFLICT if v in conflict_vertices else FOCUS if v in neighbors else TEXT
            self.canvas.itemconfigure(circle, fill=fill, outline=outline,
                                      width=3.2 if v in neighbors or v in conflict_vertices else 1.8)
            self.canvas.itemconfigure(label, fill=TEXT if color in (None,3) else "white")
            self.canvas.tag_raise(circle)
            self.canvas.tag_raise(label)

    def check(self):
        missing = len(self.puzzle.graph)-len(self.assignment)
        self.conflicts = {self.edge_key(u,v) for u,v in self.puzzle.graph.edges
                          if u in self.assignment and v in self.assignment
                          and self.assignment[u] == self.assignment[v]}
        valid, _ = validate_coloring(self.puzzle.graph, self.assignment, self.puzzle.num_colors)
        self.next_button.configure(state="normal" if valid else "disabled")
        if valid:
            self.feedback("Correct! All constraints are satisfied. Continue to the next level.", "success")
        elif missing:
            self.feedback(f"Incomplete: {missing} vertices still need colors. Red edges mark conflicts.", "error")
        else:
            self.feedback(f"Incorrect: {len(self.conflicts)} conflicting edges are highlighted in red.", "error")
        self.paint()

    def show_solution(self):
        self.assignment = dict(self.puzzle.solution)
        self.conflicts.clear()
        self.selected.clear()
        self.hovered = None
        self.shown = True
        self.next_button.configure(state="normal")
        p = self.puzzle
        self.feedback(f"Stored CSP solution: {p.assignments} assignments, {p.backtracks} backtracks, {p.time_ms:.3f} ms (offline median).", "success")
        self.paint()

    def reset(self):
        self.assignment.clear()
        self.conflicts.clear()
        self.selected.clear()
        self.hovered = None
        self.shown = False
        self.next_button.configure(state="disabled")
        self.feedback("Colors reset. Try this puzzle again.")
        self.paint()

    def next_level(self):
        if str(self.next_button.cget("state")) == "disabled":
            return
        self.completed_levels.add(self.level)
        if self.level == len(LEVELS)-1:
            if len(self.completed_levels) == len(LEVELS):
                self.feedback(f"Game complete! You completed all {len(LEVELS)} levels.", "success")
            else:
                self.feedback("Final level reached. You can jump to any other level.", "success")
            self.next_button.configure(state="disabled")
            return
        self.level += 1
        self.load_level()


def main():
    root = tk.Tk()
    try:
        bank = PuzzleBank()
        Game(root, bank)
    except Exception as error:
        messagebox.showerror("Unable to start", str(error), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
