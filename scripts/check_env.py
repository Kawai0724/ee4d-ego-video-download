import importlib
import shutil


PYTHON_MODULES = [
    "torch",
    "numpy",
    "cv2",
    "av",
    "pyrender",
    "smplx",
    "projectaria_tools",
    "loguru",
    "joblib",
]

BINARIES = ["aws", "egoexo", "ffmpeg", "hf"]


def main():
    missing_modules = []
    missing_bins = []

    for module in PYTHON_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:
            missing_modules.append((module, str(exc)))

    for binary in BINARIES:
        if shutil.which(binary) is None:
            missing_bins.append(binary)

    if missing_modules:
        print("Missing Python modules:")
        for module, exc in missing_modules:
            print(f"  - {module}: {exc}")
    else:
        print("Python modules: OK")

    if missing_bins:
        print("Missing command line tools:")
        for binary in missing_bins:
            print(f"  - {binary}")
    else:
        print("Command line tools: OK")

    if missing_modules or missing_bins:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

