import subprocess
import sys

from f1_viewer import BEST_LAP_FILE, TUNING_FILE, VARIANTS_FILE, run_viewer as run_f1_viewer
from parking_viewer import DEFAULT_REPLAY_FILE, run_viewer as run_parking_viewer


def launch_f1(mode="lap", strict=False, file_path=None):
    try:
        run_f1_viewer(mode=mode, file_path=file_path, strict=strict)
    except FileNotFoundError as exc:
        print(exc)
        if mode == "variants":
            print("Ruleaza intai optiunea 8 sau: python de_variants.py")
        elif mode == "tuning":
            print("Ruleaza intai optiunea 7 sau: python de_tuning.py")
        else:
            print("Ruleaza intai optiunea 6 sau: python f1_optimize.py")


def launch_parking_replay(path=DEFAULT_REPLAY_FILE):
    try:
        run_parking_viewer(replay_path=path)
    except FileNotFoundError as exc:
        print(exc)
        print("Foloseste modul manual sau genereaza intai fisierul din algoritmul de parcare.")


def run_script(script_name, extra_args=None):
    cmd = [sys.executable, script_name] + (extra_args or [])
    print(f"Rulare: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


def interactive_menu():
    while True:
        print("\nProiect IA - Conducere autonoma (DE)")
        print("  1. Parcare laterala (control manual)")
        print("  2. Parcare laterala (replay din results/parking_best.npz)")
        print(f"  3. Circuit F1 - viewer clasic ({BEST_LAP_FILE})")
        print(f"  4. Circuit F1 - comparatie variante DE ({VARIANTS_FILE})")
        print(f"  5. Circuit F1 - comparatie tuning NP/F/CR ({TUNING_FILE})")
        print("  6. Ruleaza optimizare F1 (f1_optimize.py)")
        print("  7. Ruleaza tuning DE si oprire stagnare (de_tuning.py)")
        print("  8. Ruleaza comparatie variante DE (de_variants.py)")
        print("  0. Iesire")

        choice = input("Alege o optiune: ").strip()
        if choice == "1":
            run_parking_viewer(replay_path=None)
        elif choice == "2":
            launch_parking_replay()
        elif choice == "3":
            launch_f1(mode="lap")
        elif choice == "4":
            launch_f1(mode="variants")
        elif choice == "5":
            launch_f1(mode="tuning")
        elif choice == "6":
            run_script("f1_optimize.py")
        elif choice == "7":
            run_script("de_tuning.py")
        elif choice == "8":
            run_script("de_variants.py")
        elif choice == "0":
            break
        else:
            print("Optiune invalida.")


def main():
    if len(sys.argv) < 2:
        interactive_menu()
        return

    mode = sys.argv[1].lower()
    extra = sys.argv[2:]
    strict = "--strict" in extra

    if mode == "parking":
        run_parking_viewer(replay_path=None)
    elif mode == "parking-replay":
        path = extra[0] if extra else DEFAULT_REPLAY_FILE
        launch_parking_replay(path)
    elif mode == "f1":
        launch_f1(mode="auto", strict=strict)
    elif mode == "f1-lap":
        launch_f1(mode="lap")
    elif mode == "f1-variants":
        launch_f1(mode="variants", strict=strict)
    elif mode == "f1-tuning":
        launch_f1(mode="tuning", strict=strict)
    elif mode == "run-f1":
        run_script("f1_optimize.py", extra)
    elif mode == "run-tuning":
        run_script("de_tuning.py", extra)
    elif mode == "run-variants":
        run_script("de_variants.py", extra)
    else:
        print(
            "Folosire: python main.py "
            "[parking | parking-replay [fisier.npz] | f1 | f1-lap | "
            "f1-variants [--strict] | f1-tuning [--strict] | "
            "run-f1 | run-tuning [...] | run-variants [...]]"
        )


if __name__ == "__main__":
    main()
