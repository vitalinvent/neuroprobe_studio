from pathlib import Path
import tkinter as tk

from neuroprobe.storage import Storage
from neuroprobe.ui import NeuroProbeApp


def main():
    data_dir = Path.home() / ".neuroprobe_studio"
    storage = Storage(data_dir / "neuroprobe.sqlite3")
    root = tk.Tk()
    NeuroProbeApp(root, storage)
    root.mainloop()


if __name__ == "__main__":
    main()
