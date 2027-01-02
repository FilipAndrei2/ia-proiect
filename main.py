import sys

from f1_viewer import main as run_f1_viewer
from parking_viewer import DEFAULT_REPLAY_FILE, run_viewer


def launch_f1():
    try:
        run_f1_viewer()
    except FileNotFoundError as exc:
        print(exc)


def launch_parking_replay(path=DEFAULT_REPLAY_FILE):
    try:
        run_viewer(replay_path=path)
    except FileNotFoundError as exc:
        print(exc)
        print("Foloseste modul manual sau genereaza intai fisierul din algoritmul de parcare.")


def interactive_menu():
    while True:
        print("\nSimulatoare conducere autonoma")
        print("  1. Parcare laterala (control manual)")
        print("  2. Parcare laterala (replay din results/parking_best.npz)")
        print("  3. Circuit F1 (viewer tur optim)")
        print("  0. Iesire")

        choice = input("Alege o optiune: ").strip()
        if choice == "1":
            run_viewer(replay_path=None)
        elif choice == "2":
            launch_parking_replay()
        elif choice == "3":
            launch_f1()
        elif choice == "0":
            break
        else:
            print("Optiune invalida.")


def main():
    if len(sys.argv) < 2:
        interactive_menu()
        return

    mode = sys.argv[1].lower()
    if mode == "parking":
        run_viewer(replay_path=None)
    elif mode == "parking-replay":
        path = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_REPLAY_FILE
        launch_parking_replay(path)
    elif mode == "f1":
        launch_f1()
    else:
        print("Folosire: python main.py [parking | parking-replay [fisier.npz] | f1]")


if __name__ == "__main__":
    main()