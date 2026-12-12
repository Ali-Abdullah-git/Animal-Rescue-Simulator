"""
Launcher for the visualizer. Choose the options, press Run, and a visualizer
window opens with those settings. Each run is a separate process, so the
launcher stays open and several runs can be started. When a visualizer run
finishes, press any key in its window to close it and return here.

Run with:  python launcher.py
Escape leaves fullscreen.
"""

import os
import subprocess
import sys
import tkinter as tk
from functools import lru_cache
from tkinter import ttk, messagebox

from interfaces import Config, Map, ROAD
from instance import generate_instance, load_grid, reachable_from

HERE = os.path.dirname(os.path.abspath(__file__))
VISUALIZER = os.path.join(HERE, "visualize.py")
MAP_SIZES = ("5", "25", "30")

# Palette
BG = "#f4f6f8"
CARD = "#ffffff"
INK = "#1f2933"
MUTED = "#6b7785"
ACCENT = "#2e7d32"
ACCENT_HOVER = "#1b5e20"
BORDER = "#d9dee4"


@lru_cache(maxsize=None)
def max_animals(map_size):
    """Number of reachable road cells on the map: the most animals it can hold.
    This is the same limit generate_instance enforces."""
    grid = load_grid(map_size)
    map_instance = Map(grid)
    reachable = reachable_from(map_instance, map_instance.base_node)
    return sum(1 for r, c in reachable if grid[r][c] == ROAD)


def _style(root):
    style = ttk.Style(root)
    style.theme_use("clam")

    root.configure(background=BG)
    style.configure("TFrame", background=BG)
    style.configure("Header.TFrame", background=ACCENT)
    style.configure("Header.TLabel", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 16, "bold"))
    style.configure("Sub.TLabel", background=ACCENT, foreground="#dcefdc",
                    font=("Segoe UI", 10))
    style.configure("Card.TLabelframe", background=CARD, bordercolor=BORDER,
                    relief="solid", borderwidth=1)
    style.configure("Card.TLabelframe.Label", background=CARD, foreground=ACCENT,
                    font=("Segoe UI", 10, "bold"))
    style.configure("Field.TLabel", background=CARD, foreground=INK,
                    font=("Segoe UI", 10))
    style.configure("Hint.TLabel", background=CARD, foreground=MUTED,
                    font=("Segoe UI", 9))
    style.configure("Card.TCheckbutton", background=CARD, foreground=INK,
                    font=("Segoe UI", 10))
    style.map("Card.TCheckbutton", background=[("active", CARD)])
    style.configure("TEntry", fieldbackground="#ffffff", bordercolor=BORDER, padding=4)
    style.configure("TSpinbox", fieldbackground="#ffffff", bordercolor=BORDER,
                    padding=4, arrowsize=12)
    style.configure("TCombobox", fieldbackground="#ffffff", bordercolor=BORDER,
                    padding=4)
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 11, "bold"), padding=(18, 10), borderwidth=0)
    style.map("Accent.TButton",
              background=[("active", ACCENT_HOVER), ("pressed", ACCENT_HOVER)],
              foreground=[("disabled", "#e0e0e0")])
    style.configure("Status.TLabel", background=BG, foreground=MUTED,
                    font=("Segoe UI", 9))


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Animal Rescue Planner - Launcher")
        self.resizable(False, False)
        _style(self)
        self._enter_fullscreen()

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self.map_size = tk.StringVar(value="25")
        self.animals = tk.StringVar(value="6")
        self.vehicles = tk.StringVar(value="2")
        self.cell_size = tk.StringVar(value="")
        self.no_paths = tk.BooleanVar(value=False)
        self.interval = tk.StringVar(value="150")
        self.status = tk.StringVar(value="Choose options and press Run.")

        self._build_header()

        center = ttk.Frame(self)
        center.grid(row=1, column=0, sticky="nsew")
        center.columnconfigure(0, weight=1)
        center.rowconfigure(0, weight=1)

        body = ttk.Frame(center, padding=(20, 16, 20, 8))
        body.columnconfigure(0, minsize=460)
        body.grid(row=0, column=0)
        self._build_map_section(body).grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self._build_simulation_section(body).grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self._build_display_section(body).grid(row=2, column=0, sticky="ew", pady=(0, 16))
        ttk.Button(body, text="Run", style="Accent.TButton",
                   command=self.run, cursor="hand2").grid(row=3, column=0, sticky="ew")

        status_bar = ttk.Frame(self, padding=(20, 8, 20, 12))
        status_bar.grid(row=2, column=0, sticky="ew")
        ttk.Label(status_bar, textvariable=self.status, style="Status.TLabel").pack(anchor="w")

        self.bind("<Return>", lambda event: self.run())
        self._on_map_change()

    # ----- window -----

    def _enter_fullscreen(self):
        try:
            self.attributes("-fullscreen", True)
        except tk.TclError:
            self.state("zoomed")
        self.bind("<Escape>", lambda event: self.attributes("-fullscreen", False))

    # ----- layout -----

    def _build_header(self):
        header = ttk.Frame(self, style="Header.TFrame", padding=(20, 16))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Animal Rescue Planner", style="Header.TLabel").pack(anchor="w")
        ttk.Label(header, text="Choose a scenario, then start the visualizer.",
                  style="Sub.TLabel").pack(anchor="w")

    @staticmethod
    def _card(parent, title):
        card = ttk.LabelFrame(parent, text=title, padding=(16, 10), style="Card.TLabelframe")
        card.columnconfigure(1, weight=1)
        return card

    @staticmethod
    def _field(card, row, label, widget, hint=None):
        """Adds a label, a widget and an optional hint. Returns the hint label, if any."""
        ttk.Label(card, text=label, style="Field.TLabel").grid(
            row=row, column=0, sticky="w", pady=(6, 0), padx=(0, 16))
        widget.grid(row=row, column=1, sticky="ew", pady=(6, 0))
        if hint is None:
            return None
        hint_label = ttk.Label(card, text=hint, style="Hint.TLabel")
        hint_label.grid(row=row + 1, column=1, sticky="w", pady=(2, 0))
        return hint_label

    def _build_map_section(self, parent):
        card = self._card(parent, "Map")
        combo = ttk.Combobox(card, textvariable=self.map_size, values=MAP_SIZES,
                             state="readonly", width=12)
        combo.bind("<<ComboboxSelected>>", self._on_map_change)
        self._field(card, 0, "Map size", combo,
                    hint="5 is the small exact-comparison map; 25 and 30 are the large maps.")
        return card

    def _build_simulation_section(self, parent):
        card = self._card(parent, "Simulation")
        self._animals_spin = ttk.Spinbox(card, from_=1, to=60, textvariable=self.animals, width=12)
        vehicles = ttk.Spinbox(card, from_=1, to=6, textvariable=self.vehicles, width=12)
        self._animal_hint = self._field(card, 0, "Animals", self._animals_spin,
                                        hint="Animals that need a shelter.")
        self._field(card, 2, "Vehicles", vehicles,
                    hint="Vehicles that collect and deliver (1 to 6).")
        return card

    def _build_display_section(self, parent):
        card = self._card(parent, "Display")
        cell = ttk.Entry(card, textvariable=self.cell_size, width=14)
        interval = ttk.Spinbox(card, from_=20, to=2000, increment=10,
                               textvariable=self.interval, width=12)
        self._field(card, 0, "Cell size (inches)", cell,
                    hint="Leave blank for the default for the map size.")
        self._field(card, 2, "Frame interval (ms)", interval,
                    hint="Milliseconds between animation frames. Higher is slower.")
        ttk.Checkbutton(card, text="Hide full route lines", variable=self.no_paths,
                        style="Card.TCheckbutton").grid(row=4, column=0, columnspan=2,
                                                        sticky="w", pady=(10, 0))
        return card

    # ----- behaviour -----

    def _on_map_change(self, event=None):
        """Updates the animal limit for the selected map and clamps the current value."""
        cap = max_animals(int(self.map_size.get()))
        self._animals_spin.configure(to=cap)
        self._animal_hint.configure(text=f"Animals that need a shelter (1 to {cap} on this map).")
        try:
            value = int(self.animals.get())
        except ValueError:
            value = 1
        if value > cap or value < 1:
            self.animals.set(str(min(max(value, 1), cap)))

    def _read_options(self):
        """Returns (map_size, animals, vehicles, cell, interval), or raises ValueError."""
        map_size = int(self.map_size.get())
        try:
            animals = int(self.animals.get())
            vehicles = int(self.vehicles.get())
            interval = int(self.interval.get())
        except ValueError:
            raise ValueError("Animals, vehicles and interval must be whole numbers.")
        cap = max_animals(map_size)
        if not 1 <= animals <= cap:
            raise ValueError(f"A {map_size}x{map_size} map holds 1 to {cap} animals.")
        if vehicles < 1:
            raise ValueError("Vehicles must be at least 1.")
        if interval < 20:
            raise ValueError("Frame interval must be at least 20 ms.")

        cell = None
        text = self.cell_size.get().strip()
        if text:
            try:
                cell = float(text)
            except ValueError:
                raise ValueError("Cell size must be a number, or blank for the default.")
            if cell <= 0:
                raise ValueError("Cell size must be greater than zero.")

        return map_size, animals, vehicles, cell, interval

    @staticmethod
    def _check_fits(map_size, animals, vehicles):
        """Raises ValueError if the map cannot hold this many animals."""
        config = Config(map_size=map_size, num_animals=animals,
                        num_vehicles=vehicles, seed=42)
        generate_instance(config)

    def run(self):
        try:
            map_size, animals, vehicles, cell, interval = self._read_options()
            self._check_fits(map_size, animals, vehicles)
        except ValueError as err:
            messagebox.showerror("Cannot start", str(err), parent=self)
            return

        args = [sys.executable, VISUALIZER,
                "--map-size", str(map_size),
                "--animals", str(animals),
                "--vehicles", str(vehicles),
                "--interval", str(interval)]
        if cell is not None:
            args += ["--cell-size", str(cell)]
        if self.no_paths.get():
            args.append("--no-paths")

        subprocess.Popen(args, cwd=HERE)
        self.status.set(f"Started {map_size}x{map_size}, {animals} animals, "
                        f"{vehicles} vehicle(s).")


if __name__ == "__main__":
    Launcher().mainloop()